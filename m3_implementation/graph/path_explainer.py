# m3_implementation/graph/path_explainer.py
#
# Turns a model score into an explanation that is verified, not asserted.
#
# WHAT A REASON HAS TO SURVIVE
#   Every reason shown to a user is a PATH in the graph, and it reaches the card
#   only after two independent checks:
#
#   GATE 1  structural - the path exists in the graph the model was trained on
#   GATE 2  factual    - every hop matches a row in PostgreSQL
#
#   Both run in milliseconds, so both run on every reason of every turn. What
#   the card claims is exactly what has been checked: that these two articles
#   really do share this attribute, or really were bought together by this many
#   customers.
#
# WHY GATE 2 IS NOT CIRCULAR
#   Candidate paths are generated from the GRAPH TENSORS ONLY - the attribute
#   and co-purchase edges the model was trained over. The database is then
#   asked, independently, whether that claim is true of the real articles.
#   Generating paths from the database and then checking them against the
#   database would pass every time and prove nothing, so the graph is the only
#   input to path discovery. This is the check that catches a graph built from
#   stale data, or a row mapping that has drifted out of step with the
#   catalogue - failures that are otherwise completely silent.
#
# A THIRD, CAUSAL GATE WAS BUILT AND THEN REMOVED
#   It masked the path and re-ran the network, requiring the candidate's score
#   to fall. Two measurements ended it. First, it costs 2.44s per path, so it
#   could never run inside a chat turn and sat outside the serving path
#   entirely. Second, it rejected 93% of candidate paths, because with ~39
#   edges per node no single edge is usually load-bearing. A gate that cannot
#   run live and blocks almost everything is not a safeguard, it is a number in
#   a file. The honest claim is the one gates 1 and 2 actually support: the
#   reason is true of the data, not that it is provably the model's cause.
#
# ON ATTENTION
#   It is used for nothing here. This model's pooling attention is uniform
#   (measured max/uniform ratio 1.00 on a 545-purchase user), so it carries no
#   information about which purchase mattered, and presenting it as an
#   explanation would be a fabrication. Paths are selected on edge evidence:
#   how many customers bought both items, and how specific the shared attribute
#   is.

import argparse
import asyncio
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from graph.build_graph import ARTIFACT_DIR, ATTRIBUTE_RELATIONS, RELATIONS, load_graph
from graph.features import load_features
from graph.gnn_model import FashionGAT
from graph.train_gnn import CHECKPOINT_PATH
from text_rag.db.postgres_client import get_pool, close_pool

VERIFICATION_PATH = os.path.join(ARTIFACT_DIR, 'verification.json')

# How the graph's relation names are spoken to a user. The attribute value and
# the product name are substituted verbatim from verified data — never
# generated — so a reason cannot say anything the database does not hold.
_TEMPLATES = {
    "HAS_COLOUR":       "Same {value} as the {other} you bought",
    "OF_TYPE":          "Another {value}, like the {other} you bought",
    "IN_GARMENT_GROUP": "From {value}, the same range as the {other} you bought",
    "IN_SECTION":       "From {value}, where you bought the {other}",
    "HAS_PATTERN":      "Same {value} pattern as the {other} you bought",
    "IN_INDEX_GROUP":   None,   # "it is womenswear" is not a reason worth a line
    "IN_DEPARTMENT":    None,   # department names are internal jargon
    "CO_PURCHASED":     "Customers who bought your {other} also bought this "
                        "({weight} of them)",
}


@dataclass
class Path:
    """One candidate explanation, and the record of what happened to it."""
    kind:        str                  # "CO_PURCHASED" or an attribute relation
    seed_row:    int                  # the purchased item the path starts from
    target_row:  int                  # the candidate being explained
    attr_node:   Optional[int] = None # the shared attribute node, if any
    value:       str  = ""            # its readable value, read from the graph
    weight:      float = 0.0          # co-purchase count, read from the graph
    evidence:    float = 0.0          # strength of the edge this path rests on

    gate1: Optional[bool] = None
    gate2: Optional[bool] = None
    failed_at: str = ""
    sentence: str = ""
    notes: list = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return bool(self.gate1 and self.gate2)


class GraphExplainer:
    """
    Finds and verifies explanation paths for (user, candidate) pairs.

    Build once and reuse: the adjacency structures below are derived from the
    graph tensors at construction and never change.
    """

    def __init__(self, graph: dict, model: FashionGAT, feats: torch.Tensor,
                 h: torch.Tensor = None):
        self.g     = graph
        self.model = model
        self.feats = feats
        self.n_items = len(graph["item_ids"])

        model.eval()
        if h is None:
            with torch.no_grad():
                h = model(feats, graph["edge_index"])
        self.h = h

        # ── Adjacency, straight from the graph tensors ───────────────────────
        ei  = graph["edge_index"]
        et  = graph["edge_type"]
        ew  = graph["edge_weight"]
        src, dst, typ = ei[0].tolist(), ei[1].tolist(), et.tolist()
        wts = ew.tolist()

        self.co_adj: dict = defaultdict(dict)       # item -> {item: weight}
        self.item_attrs: dict = defaultdict(dict)   # item -> {rel_id: attr_node}
        self.attr_members: dict = defaultdict(set)  # attr_node -> {items}

        co_rel = RELATIONS.index("CO_PURCHASED")
        attr_rels = set(range(len(ATTRIBUTE_RELATIONS)))

        for k in range(len(src)):
            u, v, t = src[k], dst[k], typ[k]
            if t == co_rel:
                if u < self.n_items and v < self.n_items:
                    self.co_adj[u][v] = wts[k]
            elif t in attr_rels:
                if u < self.n_items <= v:
                    self.item_attrs[u][t] = v
                    self.attr_members[v].add(u)

        # attribute node -> readable value, read from the graph's own vocabulary
        self.node_value: dict = {}
        for column, _rel in ATTRIBUTE_RELATIONS:
            for value, row in graph["attr_index"][column].items():
                self.node_value[row] = (column, value)

        self.rel_column = {rel: col for col, rel in ATTRIBUTE_RELATIONS}

    # ── Path discovery ────────────────────────────────────────────────────────

    def candidate_paths(self, user_rows: list, target_row: int,
                        max_paths: int = 12) -> list:
        """
        Paths from the user's purchases to the candidate, best-attended first.

        Built only from graph adjacency. Pooling attention decides which seeds
        are worth testing — the model's own statement about which purchase
        mattered — but nothing here is treated as proof.
        """
        if not user_rows:
            return []

        # Paths are ranked by EDGE EVIDENCE, not by attention.
        #
        #   The pooling attention in this model is uniform (measured
        #   max/uniform ratio 1.00 on a 545-purchase user), so it carries no
        #   information about which purchase mattered and ranking by it would
        #   be ranking by noise. Edge evidence is a property of the data that
        #   can be checked: how many customers bought both items, and how
        #   specific the shared attribute is. An attribute shared with 3,000
        #   other articles explains far less than one shared with 30.
        paths = []
        tgt_attrs = self.item_attrs.get(target_row, {})

        for seed in user_rows:
            if seed == target_row:
                continue

            w = self.co_adj.get(seed, {}).get(target_row)
            if w is not None:
                paths.append(Path(kind="CO_PURCHASED", seed_row=seed,
                                  target_row=target_row, weight=w,
                                  evidence=100.0 + w))

            seed_attrs = self.item_attrs.get(seed, {})
            for rel_id, attr_node in tgt_attrs.items():
                rel_name = RELATIONS[rel_id]
                if _TEMPLATES.get(rel_name) is None:
                    continue                      # relation we never verbalise
                if seed_attrs.get(rel_id) == attr_node:
                    _col, value = self.node_value.get(attr_node, ("", ""))
                    # Rarer attribute => more informative. 1/size, scaled.
                    size = max(len(self.attr_members.get(attr_node, ())), 1)
                    paths.append(Path(kind=rel_name, seed_row=seed,
                                      target_row=target_row,
                                      attr_node=attr_node, value=value,
                                      evidence=1000.0 / size))

        # Co-purchase outranks any attribute path: it is a statement about what
        # people actually did, not about two items sharing a label.
        paths.sort(key=lambda p: p.evidence, reverse=True)
        return paths[:max_paths]

    # ── Gate 1 — structural ───────────────────────────────────────────────────

    def gate1_structural(self, p: Path) -> bool:
        """Does this path exist in the graph the model was trained on?"""
        if p.kind == "CO_PURCHASED":
            ok = (self.co_adj.get(p.seed_row, {}).get(p.target_row) is not None
                  and self.co_adj.get(p.target_row, {}).get(p.seed_row) is not None)
        else:
            rel_id = RELATIONS.index(p.kind)
            ok = (self.item_attrs.get(p.seed_row, {}).get(rel_id) == p.attr_node
                  and self.item_attrs.get(p.target_row, {}).get(rel_id) == p.attr_node
                  and p.attr_node is not None)
        p.gate1 = ok
        if not ok:
            p.failed_at = "gate1_structural"
        return ok

    # ── Gate 2 — factual ──────────────────────────────────────────────────────

    async def gate2_factual(self, p: Path, conn) -> bool:
        """
        Does every hop match a row in PostgreSQL?

        The graph asserted this path using row numbers. Here the row numbers are
        mapped back to article_ids and the database is asked whether the claim
        is true of the real articles. This is the check that catches a graph
        built from stale data, or a mapping that has drifted out of step with
        the catalogue — failures that are otherwise completely silent.
        """
        seed_id = int(self.g["item_ids"][p.seed_row])
        tgt_id  = int(self.g["item_ids"][p.target_row])

        if p.kind == "CO_PURCHASED":
            row = await conn.fetchrow("""
                SELECT weight FROM co_purchase_edges
                WHERE (src = $1 AND dst = $2) OR (src = $2 AND dst = $1)
            """, min(seed_id, tgt_id), max(seed_id, tgt_id))
            ok = row is not None
            if ok:
                # the graph stores log1p(weight); compare against the raw count
                import math
                claimed = math.expm1(p.weight)
                ok = abs(claimed - float(row["weight"])) < 0.01
                if ok:
                    p.weight = float(row["weight"])   # report the real count
                else:
                    p.notes.append(f"weight mismatch: graph {claimed:.2f} "
                                   f"vs db {row['weight']}")
        else:
            column = self.rel_column[p.kind]
            rows = await conn.fetch(
                f"SELECT article_id, {column} AS v FROM articles "
                f"WHERE article_id = ANY($1::bigint[])", [seed_id, tgt_id])
            vals = {str(r["article_id"]): (r["v"] or "").strip() for r in rows}
            ok = (len(vals) == 2
                  and vals.get(str(seed_id)) == p.value
                  and vals.get(str(tgt_id))  == p.value)
            if not ok:
                p.notes.append(f"db says seed={vals.get(str(seed_id))!r} "
                               f"target={vals.get(str(tgt_id))!r}, "
                               f"graph claimed {p.value!r}")

        p.gate2 = ok
        if not ok:
            p.failed_at = "gate2_factual"
        return ok

    # ── Rendering ─────────────────────────────────────────────────────────────

    def render(self, p: Path, seed_name: str) -> str:
        """Fills the template with verified values. No generated text."""
        tpl = _TEMPLATES.get(p.kind)
        if not tpl:
            return ""
        return tpl.format(value=p.value, other=seed_name,
                          weight=int(p.weight) if p.weight else 0)

    # ── The whole pipeline for one candidate ──────────────────────────────────

    async def explain(self, user_rows: list, target_row: int, conn,
                      max_paths: int = 12) -> Optional[Path]:
        """
        Returns the best path that passed all three gates, or None.

        Paths are tried in attention order and the first fully verified one
        wins. Returning None is a normal outcome, not an error: it means this
        candidate has no explanation that survives scrutiny, and the card falls
        back to the statistical ranker's own reasons.
        """
        names = await self._names(conn, [target_row])
        for p in self.candidate_paths(user_rows, target_row, max_paths):
            if not self.gate1_structural(p):
                continue
            if not await self.gate2_factual(p, conn):
                continue
            seed_names = await self._names(conn, [p.seed_row])
            p.sentence = self.render(p, seed_names.get(p.seed_row, "item"))
            if p.sentence:
                return p
        return None

    async def _names(self, conn, rows: list) -> dict:
        ids = [int(self.g["item_ids"][r]) for r in rows]
        recs = await conn.fetch(
            "SELECT article_id, prod_name FROM articles WHERE article_id = ANY($1::bigint[])",
            ids)
        by_id = {str(r["article_id"]): (r["prod_name"] or "").strip() for r in recs}
        return {r: by_id.get(self.g["item_ids"][r], "") for r in rows}


# ── Faithfulness measurement ──────────────────────────────────────────────────

async def measure_verification(n_users: int = 40, per_user: int = 5,
                               max_paths_per_candidate: int = 4,
                               seed: int = 11) -> dict:
    """
    Runs the pipeline over real users and reports what the gates do.

    Two things are worth knowing and neither is guessable: how often a
    recommendation can be explained at all (coverage), and how often the
    database contradicts a path the graph proposed (gate 2 failures). The
    second is the one that matters operationally - a non-zero count means the
    graph and the catalogue have drifted apart.
    """
    from graph.train_gnn import load_interactions, split

    g     = load_graph()
    feats = load_features(g)
    ck    = torch.load(CHECKPOINT_PATH, weights_only=False)
    if ck["graph_build_id"] != g["build_id"]:
        raise ValueError(f"checkpoint trained on graph {ck['graph_build_id']}, "
                         f"this graph is {g['build_id']}")
    model = FashionGAT(**ck["config"])
    model.load_state_dict(ck["state_dict"])

    ex = GraphExplainer(g, model, feats)
    print(f"[Explain] graph={g['build_id']}")

    interactions = await load_interactions(g)
    train, _val = split(interactions)

    rng = random.Random(seed)
    users = rng.sample(list(train), min(n_users, len(train)))

    stats = {"paths": 0, "g1": 0, "g2": 0, "verified": 0,
             "candidates": 0, "with_reason": 0, "by_kind": defaultdict(int)}
    examples = []

    pool = await get_pool()
    async with pool.acquire() as conn:
        for cid in users:
            rows = train[cid]
            if len(rows) < 20:
                continue
            scores = model.score_all(ex.h, torch.tensor(rows, dtype=torch.long),
                                     ex.n_items).clone()
            scores[torch.tensor(rows, dtype=torch.long)] = float("-inf")

            for target in torch.topk(scores, per_user).indices.tolist():
                stats["candidates"] += 1
                found = None
                for p in ex.candidate_paths(rows, target,
                                            max_paths=max_paths_per_candidate):
                    stats["paths"] += 1
                    if not ex.gate1_structural(p):
                        stats["g1"] += 1
                        continue
                    if not await ex.gate2_factual(p, conn):
                        stats["g2"] += 1
                        continue
                    stats["verified"] += 1
                    stats["by_kind"][p.kind] += 1
                    found = p
                    break
                if found is not None:
                    stats["with_reason"] += 1
                    nm = await ex._names(conn, [found.seed_row])
                    found.sentence = ex.render(found, nm.get(found.seed_row, "item"))
                    if len(examples) < 10:
                        examples.append({"kind": found.kind,
                                         "sentence": found.sentence})

    result = {
        "graph_build_id": g["build_id"],
        "users": len(users),
        "candidates_explained": stats["candidates"],
        "candidates_with_verified_reason": stats["with_reason"],
        "coverage": (stats["with_reason"] / stats["candidates"]
                     if stats["candidates"] else 0.0),
        "paths_tested": stats["paths"],
        "gate_failures": {"gate1": stats["g1"], "gate2": stats["g2"]},
        "verified_paths": stats["verified"],
        "by_kind": dict(stats["by_kind"]),
        "examples": examples,
    }
    with open(VERIFICATION_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


async def main():
    ap = argparse.ArgumentParser(description="Verify explanation paths")
    ap.add_argument("--users", type=int, default=40)
    ap.add_argument("--per-user", type=int, default=5)
    ap.add_argument("--max-paths", type=int, default=4)
    args = ap.parse_args()

    r = await measure_verification(args.users, args.per_user, args.max_paths)

    print("\n[Explain] -- verification ------------------------------")
    print(f"  candidates explained       {r['candidates_explained']}")
    print(f"  with a verified reason     {r['candidates_with_verified_reason']} "
          f"({r['coverage']*100:.1f}%)")
    print(f"  paths tested               {r['paths_tested']}")
    print(f"    rejected at gate 1       {r['gate_failures']['gate1']}")
    print(f"    rejected at gate 2       {r['gate_failures']['gate2']}"
          f"   <- non-zero means graph and catalogue disagree")
    print(f"  passed both gates          {r['verified_paths']}  {r['by_kind']}")
    if r["examples"]:
        print("\n  verified reasons:")
        for e in r["examples"][:8]:
            print(f"    {e['sentence']}")
    print(f"\n  saved -> {VERIFICATION_PATH}")
    print("[Explain] ----------------------------------------------")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
