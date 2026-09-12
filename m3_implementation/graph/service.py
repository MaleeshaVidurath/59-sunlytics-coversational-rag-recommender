# m3_implementation/graph/service.py
#
# Serving interface for the graph model — the bridge between the trained
# artifacts and PersonalizedRanker.
#
# THREE THINGS THIS HAS TO GET RIGHT
#
#   1. OPTIONAL. If the artifacts have not been built, or torch is not
#      installed, or the checkpoint does not match the graph, this returns None
#      and the ranker simply runs its other 14 components. The graph is an
#      additional signal, never a dependency — a recommender that stops working
#      because a model file is missing is worse than one without the model.
#
#   2. LOADED ONCE. Building node embeddings costs ~2.3s. That happens on first
#      use and is then reused for the life of the process. Per request it is a
#      few tensor indexes.
#
#   3. VERIFIED, AND ONLY CLAIMS WHAT WAS VERIFIED. Every reason passes the
#      structural gate (the path exists in the graph the model was trained on)
#      and the factual gate (every hop matches a PostgreSQL row). Both are
#      milliseconds — a dict lookup and two batched queries — so both run on
#      every reason of every turn. The sentence states a co-purchase count or a
#      shared attribute, which is exactly what those two gates establish, and
#      never claims to be the model's causal reason.

import os
import sys
import threading
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

_LOCK = threading.Lock()
_SINGLETON = "unset"      # "unset" -> not tried yet; None -> tried and failed


class GraphSignal:
    """Scores candidates and produces verified reasons for them."""

    def __init__(self, graph, model, feats, explainer):
        self.g   = graph
        self.model = model
        self.feats = feats
        self.ex  = explainer
        self.h   = explainer.h
        self.item_index = graph["item_index"]
        self.n_items = len(graph["item_ids"])

    # ── Construction ──────────────────────────────────────────────────────────

    @classmethod
    def get(cls) -> Optional["GraphSignal"]:
        """
        Returns the shared instance, or None when the graph is unavailable.

        Every failure path is swallowed and logged once: a missing artifact is a
        normal state for a checkout that has never run the build, not an error
        worth breaking a user's search over.
        """
        global _SINGLETON
        if _SINGLETON != "unset":
            return _SINGLETON

        with _LOCK:
            if _SINGLETON != "unset":
                return _SINGLETON
            try:
                import torch
                from graph.build_graph import load_graph
                from graph.features import load_features
                from graph.gnn_model import FashionGAT
                from graph.path_explainer import GraphExplainer
                from graph.train_gnn import CHECKPOINT_PATH

                graph = load_graph()
                feats = load_features(graph)
                ck    = torch.load(CHECKPOINT_PATH, weights_only=False)

                if ck.get("graph_build_id") != graph["build_id"]:
                    raise ValueError(
                        f"checkpoint was trained on graph "
                        f"{ck.get('graph_build_id')} but the graph on disk is "
                        f"{graph['build_id']} — retrain or rebuild")

                model = FashionGAT(**ck["config"])
                model.load_state_dict(ck["state_dict"])
                model.eval()

                ex = GraphExplainer(graph, model, feats)
                _SINGLETON = cls(graph, model, feats, ex)
                print(f"[GraphSignal] ready — graph={graph['build_id']} "
                      f"nodes={graph['num_nodes']:,} "
                      f"val_auc={ck.get('best', {}).get('auc', 0):.4f}")
            except Exception as e:
                print(f"[GraphSignal] unavailable, ranker will run without it: {e}")
                _SINGLETON = None
        return _SINGLETON

    # ── Row resolution ────────────────────────────────────────────────────────

    def rows_for(self, article_ids) -> list:
        """Graph rows for article ids, silently dropping ids the graph lacks."""
        out = []
        for aid in article_ids or []:
            row = self.item_index.get(str(aid).strip())
            if row is not None:
                out.append(row)
        return out

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score_candidates(self, user_rows: list, candidate_rows: list) -> dict:
        """
        {graph row: score in 0..1} for the candidates, or {} with no history.

        Raw scores are temperature-scaled cosines whose useful range shifts with
        the user. They are min-max normalised across THIS candidate set so the
        component contributes a comparable amount for every user, the same way
        the semantic component is normalised against the best score in its pool.
        """
        if not user_rows or not candidate_rows:
            return {}
        import torch
        with torch.no_grad():
            u = torch.tensor(user_rows, dtype=torch.long)
            c = torch.tensor(candidate_rows, dtype=torch.long)
            items = self.h[c]
            profs = self.model.profile(self.h, u, target=items)
            raw   = self.model.score(profs, items)
            if raw.dim() == 2:            # [N, N] when both are batched
                raw = raw.diagonal()
            lo, hi = float(raw.min()), float(raw.max())
            span = hi - lo
            norm = ((raw - lo) / span) if span > 1e-6 else torch.full_like(raw, 0.5)
        return {int(r): float(v) for r, v in zip(candidate_rows, norm.tolist())}

    # ── Reasons ───────────────────────────────────────────────────────────────

    async def reasons_for(self, user_rows: list, candidate_rows: list,
                          conn) -> dict:
        """
        {graph row: sentence} for candidates that have a verified path.

        Gate 1 is a dictionary lookup per path. Gate 2 is batched into two
        queries for the whole candidate set rather than one per path, because a
        chat turn cannot afford thirty round trips. Candidates with no
        surviving path simply get no entry, and their card falls back to the
        statistical ranker's own reasons.
        """
        if not user_rows or not candidate_rows:
            return {}

        # ── discover paths (graph only) and apply gate 1 ─────────────────────
        best = {}
        for row in candidate_rows:
            for p in self.ex.candidate_paths(user_rows, row, max_paths=4):
                if self.ex.gate1_structural(p):
                    best[row] = p
                    break

        if not best:
            return {}

        # ── gate 2, batched ─────────────────────────────────────────────────
        ids = set()
        for p in best.values():
            ids.add(int(self.g["item_ids"][p.seed_row]))
            ids.add(int(self.g["item_ids"][p.target_row]))
        id_list = list(ids)

        cols = ", ".join(sorted({self.ex.rel_column[p.kind]
                                 for p in best.values()
                                 if p.kind != "CO_PURCHASED"}))
        select_cols = f"article_id, prod_name{', ' + cols if cols else ''}"
        rows = await conn.fetch(
            f"SELECT {select_cols} FROM articles WHERE article_id = ANY($1::bigint[])",
            id_list)
        db = {str(r["article_id"]): r for r in rows}

        co_pairs = {}
        co_claims = [(min(int(self.g["item_ids"][p.seed_row]),
                          int(self.g["item_ids"][p.target_row])),
                      max(int(self.g["item_ids"][p.seed_row]),
                          int(self.g["item_ids"][p.target_row])))
                     for p in best.values() if p.kind == "CO_PURCHASED"]
        if co_claims:
            # Both endpoint lists in one query. This can return pairs that were
            # not claimed (any src crossed with any dst), which is harmless:
            # the lookup below asks for exact pairs only.
            cp = await conn.fetch("""
                SELECT src, dst, weight FROM co_purchase_edges
                WHERE src = ANY($1::bigint[]) AND dst = ANY($2::bigint[])
            """, [a for a, _ in co_claims], [b for _, b in co_claims])
            co_pairs = {(int(r["src"]), int(r["dst"])): int(r["weight"]) for r in cp}

        out = {}
        for row, p in best.items():
            seed_id = str(self.g["item_ids"][p.seed_row])
            tgt_id  = str(self.g["item_ids"][p.target_row])
            seed_rec, tgt_rec = db.get(seed_id), db.get(tgt_id)
            if not seed_rec or not tgt_rec:
                continue

            if p.kind == "CO_PURCHASED":
                key = (min(int(seed_id), int(tgt_id)), max(int(seed_id), int(tgt_id)))
                w = co_pairs.get(key)
                if w is None:
                    continue                      # gate 2 failed
                p.weight = float(w)
            else:
                col = self.ex.rel_column[p.kind]
                if ((seed_rec[col] or "").strip() != p.value
                        or (tgt_rec[col] or "").strip() != p.value):
                    continue                      # gate 2 failed
            p.gate2 = True

            sentence = self.ex.render(p, (seed_rec["prod_name"] or "").strip())
            if sentence:
                out[row] = sentence
        return out
