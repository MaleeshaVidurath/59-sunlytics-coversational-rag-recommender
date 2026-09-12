# m3_implementation/graph/features.py
#
# Initial item features for the graph model.
#
# The 384-dimensional sentence embedding of every article already exists in
# Qdrant — it is what semantic search runs on. Pulling those vectors instead of
# re-embedding means the graph model starts from exactly the same notion of
# "what this product is" that retrieval uses, and costs seconds instead of a
# full pass over 41,794 descriptions.
#
# The file records the graph's build_id. Features are ordered by graph row, so a
# feature file paired with a different graph would silently hand every item the
# wrong vector; the load path refuses that rather than training on it.

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from graph.build_graph import ARTIFACT_DIR, load_graph

FEATURES_PATH = os.path.join(ARTIFACT_DIR, 'item_features.pt')


def build_features(graph: dict = None, out_path: str = FEATURES_PATH) -> dict:
    """Fetches every article vector from Qdrant, ordered by graph row."""
    from text_rag.config import QDRANT_COLLECTION, QDRANT_VECTOR_SIZE
    from text_rag.db.qdrant_client import get_qdrant

    g = graph or load_graph()
    item_ids = g["item_ids"]
    client   = get_qdrant()

    print(f"[Features] scrolling {QDRANT_COLLECTION} for {len(item_ids):,} vectors...")
    vectors, offset, fetched = {}, None, 0
    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=2048, offset=offset,
            with_vectors=True, with_payload=True,
        )
        if not points:
            break
        for p in points:
            aid = str((p.payload or {}).get("article_id") or p.id)
            if p.vector is not None:
                vectors[aid] = p.vector
        fetched += len(points)
        if offset is None:
            break
    print(f"[Features] fetched {fetched:,} points, {len(vectors):,} with vectors")

    # Rows with no vector keep zeros. The projection layer maps zeros to a
    # constant, so such an item still has attribute and co-purchase edges to
    # learn from — it simply contributes no text signal.
    feats   = torch.zeros(len(item_ids), QDRANT_VECTOR_SIZE, dtype=torch.float32)
    missing = 0
    for row, aid in enumerate(item_ids):
        v = vectors.get(aid)
        if v is None:
            missing += 1
        else:
            feats[row] = torch.tensor(v, dtype=torch.float32)

    artifact = {
        "build_id": g["build_id"],
        "dim":      QDRANT_VECTOR_SIZE,
        "n_items":  len(item_ids),
        "missing":  missing,
        "features": feats,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(artifact, out_path)

    norms = feats.norm(dim=1)
    print(f"[Features] saved {out_path} "
          f"({os.path.getsize(out_path)/1e6:.1f} MB) "
          f"shape={tuple(feats.shape)} missing={missing}")
    print(f"[Features] vector norms: min={float(norms.min()):.3f} "
          f"mean={float(norms.mean()):.3f} max={float(norms.max()):.3f}")
    return artifact


def load_features(graph: dict, path: str = FEATURES_PATH) -> torch.Tensor:
    """
    Loads the feature matrix, refusing one built against a different graph.

    This is the check that stops the quietest possible failure in the whole
    pipeline: features in the wrong row order train perfectly well and produce
    confident recommendations for entirely the wrong products.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No features at {path}. Run: python -m graph.features")
    art = torch.load(path, weights_only=False)
    if art["build_id"] != graph["build_id"]:
        raise ValueError(
            f"Feature file was built for graph {art['build_id']} but this graph "
            f"is {graph['build_id']}. Rebuild with: python -m graph.features")
    if art["n_items"] != len(graph["item_ids"]):
        raise ValueError(
            f"Feature rows ({art['n_items']}) do not match graph items "
            f"({len(graph['item_ids'])})")
    return art["features"]


if __name__ == "__main__":
    argparse.ArgumentParser(description="Build item features from Qdrant").parse_args()
    build_features()
