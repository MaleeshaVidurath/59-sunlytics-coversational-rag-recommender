# m3_implementation/graph/build_graph.py
#
# Builds the fashion knowledge graph the path-verified ranker reasons over.
#
# WHAT THE GRAPH IS
#   Item nodes joined to the attribute values they hold, plus item-to-item edges
#   carrying collaborative signal, plus item-to-age-bucket edges carrying who
#   actually buys each article.
#
# WHY THERE ARE NO USER NODES
#   The dataset holds 250 customers. A learnable embedding per user is 250
#   vectors fitted on 250 users: it memorises, and it cannot score anybody new.
#   Here a user is represented at query time as the SET of items they bought, so
#   the model is inductive — a first purchase is enough to produce a profile —
#   and every element of that representation is a real article_id that can be
#   looked up and verified.
#
# WHY ORDER IS FIXED EVERYWHERE
#   Node rows are assigned from sorted vocabularies, never from whatever order
#   the database returned. A rebuild therefore produces identical row numbers,
#   which is what lets a trained model and a graph file be checked against each
#   other instead of silently disagreeing about which row is which product.
#
# CO-PURCHASE THRESHOLD — CHOSEN FROM THE DATA, NOT BY FEEL
#   Pairs at weight 1 are 95% of all pairs (32.6M of 34.4M). With customers
#   buying ~518 distinct articles each, one shared purchase between two items is
#   coincidence, not signal. Measured coverage:
#
#       min_weight   edges        items covered
#            2       1,812,643    25,648  (61.4%)
#            3         192,797    13,973  (33.4%)
#            4          32,063     5,751  (13.8%)
#
#   2 is the default: it keeps a collaborative signal on 61% of the catalogue
#   for edges that cost little. Raising it trades most of that coverage away.
#
# OUTPUT
#   ONE artifact file holding the graph, both id mappings and a build_id.
#   Keeping them together is deliberate — a mapping that drifts from its graph
#   makes every explanation point at the wrong product, and separate files are
#   how that drift happens.

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from text_rag.db.article_stats import AGE_BUCKETS, MIN_AGE_SUPPORT_ARTICLE, age_bucket
from text_rag.db.postgres_client import get_pool, close_pool

ARTIFACT_DIR  = os.path.join(os.path.dirname(__file__), 'artifacts')
ARTIFACT_PATH = os.path.join(ARTIFACT_DIR, 'graph.pt')

GRAPH_VERSION = 1
DEFAULT_MIN_COPURCHASE_WEIGHT = 2

# Strongest co-purchase partners kept per item. See _fetch_co_purchase.
# 0 disables the cap and keeps every pair.
DEFAULT_MAX_COPURCHASE_DEGREE = 20

# Attribute columns that become node types, in the order their nodes are laid
# out. Each is (articles column, relation name).
ATTRIBUTE_RELATIONS = [
    ("colour_group_name",         "HAS_COLOUR"),
    ("product_type_name",         "OF_TYPE"),
    ("garment_group_name",        "IN_GARMENT_GROUP"),
    ("section_name",              "IN_SECTION"),
    ("graphical_appearance_name", "HAS_PATTERN"),
    ("index_group_name",          "IN_INDEX_GROUP"),
    ("department_name",           "IN_DEPARTMENT"),
]

RELATIONS = [name for _, name in ATTRIBUTE_RELATIONS] + ["CO_PURCHASED", "BOUGHT_BY_AGE"]


# ── The materialised co-purchase table ────────────────────────────────────────

CREATE_COPURCHASE_SQL = """
CREATE TABLE IF NOT EXISTS co_purchase_edges (
    src        BIGINT NOT NULL,
    dst        BIGINT NOT NULL,
    weight     INTEGER NOT NULL,
    built_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (src, dst)
);
CREATE INDEX IF NOT EXISTS idx_cp_src    ON co_purchase_edges(src);
CREATE INDEX IF NOT EXISTS idx_cp_dst    ON co_purchase_edges(dst);
CREATE INDEX IF NOT EXISTS idx_cp_weight ON co_purchase_edges(weight);
"""


async def build_co_purchase_table(min_weight: int = DEFAULT_MIN_COPURCHASE_WEIGHT) -> int:
    """
    Recomputes co_purchase_edges from the transactions table.

    This is the expensive query in the whole pipeline: 129k distinct
    (customer, article) rows self-join into ~36.5M candidate pairs before
    grouping, which takes a bit over a minute. It is materialised precisely so
    nothing downstream ever pays that cost again — never call it per request.

    Deduplicating to distinct (customer, article) first is what keeps it
    tractable: a customer who bought the same item nine times must contribute
    one vote to each of its pairs, not nine.

    `a.article_id < b.article_id` stores each undirected pair once. The builder
    adds the reverse direction when it assembles edge_index.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(CREATE_COPURCHASE_SQL)
        # The self-join sorts tens of millions of rows; the default work_mem
        # would spill all of it to disk.
        await conn.execute("SET work_mem = '256MB'")

        print(f"[Graph] computing co-purchase pairs (min_weight={min_weight})...")
        await conn.execute("TRUNCATE TABLE co_purchase_edges")
        await conn.execute("""
            INSERT INTO co_purchase_edges (src, dst, weight)
            WITH ua AS (
                SELECT DISTINCT customer_id, article_id
                FROM transactions
                WHERE customer_id IS NOT NULL
            )
            SELECT a.article_id, b.article_id, COUNT(*)::int
            FROM ua a
            JOIN ua b ON a.customer_id = b.customer_id
                     AND a.article_id  < b.article_id
            GROUP BY a.article_id, b.article_id
            HAVING COUNT(*) >= $1
        """, min_weight)

        count = await conn.fetchval("SELECT COUNT(*) FROM co_purchase_edges")
    print(f"[Graph] co_purchase_edges: {count:,} pairs")
    return count


# ── Node vocabularies ─────────────────────────────────────────────────────────

async def _fetch_items(conn) -> list:
    """Every article, ordered by id so row numbers are reproducible."""
    rows = await conn.fetch("""
        SELECT article_id, colour_group_name, product_type_name,
               garment_group_name, section_name, graphical_appearance_name,
               index_group_name, department_name
        FROM articles
        ORDER BY article_id
    """)
    return rows


async def _fetch_age_edges(conn) -> list:
    """
    (article_id, age, buyers) counts, for the item -> age-bucket edges.

    Bucketing happens in Python through article_stats.age_bucket so the graph
    and the ranker's age_group_match component can never disagree about where a
    boundary falls.
    """
    return await conn.fetch("""
        SELECT t.article_id, c.age, COUNT(DISTINCT t.customer_id)::int AS buyers
        FROM transactions t
        JOIN customers c ON c.customer_id = t.customer_id
        WHERE c.age IS NOT NULL
        GROUP BY t.article_id, c.age
    """)


async def _fetch_co_purchase(conn, max_degree: int) -> list:
    """
    Co-purchase pairs, keeping only each item's strongest `max_degree` partners.

    WHY CAP DEGREE RATHER THAN RAISE min_weight
      The raw distribution is extremely skewed: mean degree 141, p99 1,201,
      max 4,890. Left uncapped the graph has 3.6M co-purchase edges, and a
      multi-head GAT over that runs out of memory on CPU — measured, not
      assumed. Raising min_weight to 3 would fix the size by deleting half the
      items from the collaborative signal entirely (61.4% coverage down to
      33.4%). Capping degree instead drops each item's WEAKEST links and keeps
      every item that had any, so coverage is unchanged and the edges that
      survive are the informative ones.

    The cap is applied here, in the graph, on purpose. If training saw different
    edges from the ones the explainer later walks, a path could be "verified"
    against an edge the model never used — which would make the whole
    verification claim false.

    Each item's top-K is taken independently and the results unioned, so a pair
    survives when EITHER endpoint ranks it highly. `b` breaks weight ties so the
    selection is reproducible.
    """
    if max_degree <= 0:
        return await conn.fetch(
            "SELECT src, dst, weight FROM co_purchase_edges ORDER BY src, dst")

    return await conn.fetch("""
        WITH directed AS (
            SELECT src AS a, dst AS b, weight FROM co_purchase_edges
            UNION ALL
            SELECT dst AS a, src AS b, weight FROM co_purchase_edges
        ), ranked AS (
            SELECT a, b, weight,
                   ROW_NUMBER() OVER (PARTITION BY a
                                      ORDER BY weight DESC, b ASC) AS rn
            FROM directed
        )
        SELECT DISTINCT LEAST(a, b) AS src, GREATEST(a, b) AS dst, weight
        FROM ranked
        WHERE rn <= $1
        ORDER BY src, dst
    """, max_degree)


# ── The build ─────────────────────────────────────────────────────────────────

async def build_graph(
    min_weight:   int  = DEFAULT_MIN_COPURCHASE_WEIGHT,
    max_degree:   int  = DEFAULT_MAX_COPURCHASE_DEGREE,
    rebuild_copurchase: bool = False,
    out_path:     str  = ARTIFACT_PATH,
) -> dict:
    """Assembles the graph and writes the artifact. Returns its summary."""
    pool = await get_pool()

    async with pool.acquire() as conn:
        have_cp = await conn.fetchval("""
            SELECT to_regclass('public.co_purchase_edges') IS NOT NULL
        """)
        cp_rows = (await conn.fetchval("SELECT COUNT(*) FROM co_purchase_edges")
                   if have_cp else 0)

    if rebuild_copurchase or not cp_rows:
        await build_co_purchase_table(min_weight)
    else:
        print(f"[Graph] reusing co_purchase_edges ({cp_rows:,} pairs) "
              f"— pass --rebuild-copurchase to recompute")

    async with pool.acquire() as conn:
        items    = await _fetch_items(conn)
        age_rows = await _fetch_age_edges(conn)
        cp       = await _fetch_co_purchase(conn, max_degree)

    # ── Node layout: items first, then each attribute type, then age buckets ──
    item_ids   = [str(r["article_id"]) for r in items]
    item_index = {aid: i for i, aid in enumerate(item_ids)}
    n_items    = len(item_ids)

    attr_values: dict = {}
    for column, _rel in ATTRIBUTE_RELATIONS:
        vals = sorted({(r[column] or "").strip() for r in items} - {""})
        attr_values[column] = vals

    node_types: dict = {"item": [0, n_items]}
    attr_index: dict = {}
    cursor = n_items
    for column, _rel in ATTRIBUTE_RELATIONS:
        vals = attr_values[column]
        node_types[column] = [cursor, cursor + len(vals)]
        attr_index[column] = {v: cursor + k for k, v in enumerate(vals)}
        cursor += len(vals)

    age_index = {b: cursor + k for k, b in enumerate(AGE_BUCKETS)}
    node_types["age_bucket"] = [cursor, cursor + len(AGE_BUCKETS)]
    cursor += len(AGE_BUCKETS)
    num_nodes = cursor

    print(f"[Graph] nodes: {num_nodes:,} "
          f"(items {n_items:,}, attributes {sum(len(v) for v in attr_values.values())}, "
          f"age buckets {len(AGE_BUCKETS)})")

    # ── Edges ────────────────────────────────────────────────────────────────
    src_l, dst_l, typ_l, wgt_l = [], [], [], []
    per_relation = defaultdict(int)

    def add(u: int, v: int, rel: int, w: float):
        """Adds one undirected edge as the two directed edges a GNN needs."""
        src_l.append(u); dst_l.append(v); typ_l.append(rel); wgt_l.append(w)
        src_l.append(v); dst_l.append(u); typ_l.append(rel); wgt_l.append(w)
        per_relation[RELATIONS[rel]] += 2

    for rel_id, (column, _rel_name) in enumerate(ATTRIBUTE_RELATIONS):
        idx = attr_index[column]
        for r in items:
            value = (r[column] or "").strip()
            if value:
                add(item_index[str(r["article_id"])], idx[value], rel_id, 1.0)

    CO_REL  = RELATIONS.index("CO_PURCHASED")
    AGE_REL = RELATIONS.index("BOUGHT_BY_AGE")

    # Co-purchase weights are counts of customers, which run from 2 into the
    # dozens. Left raw they would dwarf the attribute edges' 1.0, so they are
    # log-compressed onto a comparable scale.
    import math
    for r in cp:
        u, v = item_index.get(str(r["src"])), item_index.get(str(r["dst"]))
        if u is not None and v is not None:
            add(u, v, CO_REL, float(math.log1p(r["weight"])))

    # Age edges: share of an article's buyers in each bucket. Articles with too
    # few buyers are skipped — a single buyer would produce a 100% share that
    # says nothing about who the item is for.
    by_article = defaultdict(lambda: defaultdict(int))
    for r in age_rows:
        bucket = age_bucket(r["age"])
        if bucket:
            by_article[str(r["article_id"])][bucket] += r["buyers"]

    age_edges_added = 0
    for aid, buckets in by_article.items():
        row = item_index.get(aid)
        if row is None:
            continue
        total = sum(buckets.values())
        if total < MIN_AGE_SUPPORT_ARTICLE:
            continue
        for bucket, n in buckets.items():
            add(row, age_index[bucket], AGE_REL, n / total)
            age_edges_added += 1

    edge_index  = torch.tensor([src_l, dst_l], dtype=torch.long)
    edge_type   = torch.tensor(typ_l, dtype=torch.int8)
    edge_weight = torch.tensor(wgt_l, dtype=torch.float32)

    print(f"[Graph] edges: {edge_index.shape[1]:,} directed")
    for rel in RELATIONS:
        print(f"           {rel:<18} {per_relation[rel]:>10,}")

    # ── build_id: identifies this exact graph ────────────────────────────────
    # A model checkpoint records the build_id it trained against, so loading a
    # model onto a graph it does not match is caught rather than silently
    # producing explanations about the wrong products.
    fingerprint = json.dumps({
        "version":    GRAPH_VERSION,
        "n_items":    n_items,
        "first_item": item_ids[0] if item_ids else "",
        "last_item":  item_ids[-1] if item_ids else "",
        "vocab":      {c: attr_values[c] for c, _ in ATTRIBUTE_RELATIONS},
        "age":        list(AGE_BUCKETS),
        "min_weight": min_weight,
        "max_degree": max_degree,
        "n_edges":    int(edge_index.shape[1]),
        "per_rel":    dict(per_relation),
    }, sort_keys=True).encode()
    build_id = hashlib.sha1(fingerprint).hexdigest()[:16]

    artifact = {
        "version":     GRAPH_VERSION,
        "build_id":    build_id,
        "built_at":    datetime.now(timezone.utc).isoformat(),
        "config":      {"min_copurchase_weight": min_weight,
                        "max_copurchase_degree": max_degree},
        "num_nodes":   num_nodes,
        "node_types":  node_types,
        "item_ids":    item_ids,      # row -> article_id
        "item_index":  item_index,    # article_id -> row
        "attr_values": attr_values,
        "attr_index":  attr_index,
        "age_index":   age_index,
        "relations":   RELATIONS,
        "edge_index":  edge_index,
        "edge_type":   edge_type,
        "edge_weight": edge_weight,
        "counts":      {"per_relation": dict(per_relation),
                        "age_edges": age_edges_added,
                        "co_purchase_pairs": len(cp)},
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(artifact, out_path)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"[Graph] saved {out_path} ({size_mb:.1f} MB) build_id={build_id}")
    return artifact


def load_graph(path: str = ARTIFACT_PATH) -> dict:
    """Loads the graph artifact. Raises if it has not been built yet."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No graph artifact at {path}. Run: python -m graph.build_graph")
    return torch.load(path, weights_only=False)


# ── Verification ──────────────────────────────────────────────────────────────

def verify_graph(g: dict) -> bool:
    """
    Checks the invariants a later stage would otherwise break silently.
    Returns True when every check passes.
    """
    ok = True

    def check(cond, label, detail=""):
        nonlocal ok
        if cond:
            print(f"  OK   {label}")
        else:
            ok = False
            print(f"  FAIL {label} {detail}")

    ei = g["edge_index"]
    n  = g["num_nodes"]

    check(ei.shape[0] == 2, "edge_index has shape (2, E)", str(tuple(ei.shape)))
    check(int(ei.max()) < n, "no edge points past the last node",
          f"max={int(ei.max())} num_nodes={n}")
    check(int(ei.min()) >= 0, "no negative node ids")
    check(ei.shape[1] == g["edge_type"].shape[0] == g["edge_weight"].shape[0],
          "edge_index, edge_type and edge_weight are the same length")
    check(ei.shape[1] % 2 == 0, "edge count is even (every edge is bidirectional)")

    # node_types must tile [0, num_nodes) with no gap or overlap
    spans = sorted(g["node_types"].values())
    tiled = spans[0][0] == 0 and spans[-1][1] == n and all(
        spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))
    check(tiled, "node type ranges tile the whole node space with no gaps")

    # mappings must be exact inverses
    item_ids, item_index = g["item_ids"], g["item_index"]
    check(len(item_ids) == len(item_index), "item_ids and item_index agree in size")
    check(all(item_index[a] == i for i, a in enumerate(item_ids)),
          "item_index is the exact inverse of item_ids")
    check(g["node_types"]["item"] == [0, len(item_ids)],
          "items occupy rows 0..n_items")

    # every item should carry at least the attribute edges it has values for
    deg = torch.zeros(n, dtype=torch.long)
    deg.scatter_add_(0, ei[0], torch.ones(ei.shape[1], dtype=torch.long))
    isolated = int((deg[:len(item_ids)] == 0).sum())
    check(isolated == 0, "no item node is isolated", f"{isolated} isolated")

    print(f"\n  nodes={n:,}  edges={ei.shape[1]:,}  build_id={g['build_id']}")
    return ok


# ── CLI ───────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Build the fashion knowledge graph")
    parser.add_argument("--min-weight", type=int, default=DEFAULT_MIN_COPURCHASE_WEIGHT,
                        help="minimum customers who bought both items for a "
                             "co-purchase edge (default: 2)")
    parser.add_argument("--max-degree", type=int, default=DEFAULT_MAX_COPURCHASE_DEGREE,
                        help="keep only this many strongest co-purchase partners "
                             "per item; 0 keeps all (default: 20)")
    parser.add_argument("--rebuild-copurchase", action="store_true",
                        help="recompute the co_purchase_edges table (~60s)")
    parser.add_argument("--verify", action="store_true",
                        help="verify the existing artifact, build nothing")
    args = parser.parse_args()

    if args.verify:
        g = load_graph()
        print("[Graph] -- verification --------------------------------")
        good = verify_graph(g)
        print("[Graph] ------------------------------------------------")
        await close_pool()
        sys.exit(0 if good else 1)

    g = await build_graph(min_weight=args.min_weight,
                          max_degree=args.max_degree,
                          rebuild_copurchase=args.rebuild_copurchase)
    print("\n[Graph] -- verification --------------------------------")
    good = verify_graph(g)
    print("[Graph] ------------------------------------------------")
    await close_pool()
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    asyncio.run(main())
