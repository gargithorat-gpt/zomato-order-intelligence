"""Rebuild the persisted Chroma collection (chroma_store/ is gitignored) with one command.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
from app.backends import get_embedder
from app.retrieval import build_index, get_retriever

col, vecs = build_index()
print(f"embeddings: {get_embedder().kind}")
print(f"collection '{col.name}' rebuilt in chroma_store/: {col.count()} documents, dimension {vecs.shape[1]}, "
      f"space = {col.configuration_json['hnsw']['space'] if hasattr(col, 'configuration_json') else 'cosine'}")
hits = get_retriever().dense("I want my money back for a cancelled order", n=3, where={"category": "RF"})
print("metadata-filtered query (category = RF):", [(d, round(s, 4)) for d, s in hits])
