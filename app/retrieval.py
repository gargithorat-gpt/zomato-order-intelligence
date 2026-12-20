"""Help-centre retrieval: Chroma dense index (cosine), BM25, reciprocal-rank-fusion hybrid and cross-encoder re-rank.

Every retriever indexes each policy as the string "<doc_id>: <text>", because customers quote policy identifiers.
"""
import json
import re
from functools import lru_cache

import numpy as np

from app.backends import get_cross_encoder, get_embedder

CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_N = 10


def load_corpus(path="data/help_center.json"):
    return json.load(open(path))


def indexed_string(doc):
    return f"{doc['doc_id']}: {doc['text']}"


def category_of(doc_id):
    """The two letters after 'ZPOL-', e.g. ZPOL-RF-02 -> RF."""
    return doc_id.split("-")[1]


def tokenize(text):
    """Letters-and-digits tokeniser: ZPOL-GC-04 -> ['zpol', 'gc', '04']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))


def build_index(docs=None):
    """(Re)build the persisted cosine Chroma collection. Returns (collection, vectors)."""
    docs = docs or load_corpus()
    strings = [indexed_string(d) for d in docs]
    emb = get_embedder().fit(strings)
    vecs = emb.encode(strings)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-6), "every vector must have unit length"
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[d["doc_id"] for d in docs], documents=strings, embeddings=vecs.tolist(),
            metadatas=[{"category": category_of(d["doc_id"])} for d in docs])
    return col, vecs


class Retriever:
    def __init__(self, docs=None):
        self.docs = docs or load_corpus()
        self.ids = [d["doc_id"] for d in self.docs]
        self.strings = [indexed_string(d) for d in self.docs]
        self.text = {d["doc_id"]: d["text"] for d in self.docs}
        self.embedder = get_embedder().fit(self.strings)
        self.col = _client().get_or_create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
        if self.col.count() != len(self.docs):
            self.col, _ = build_index(self.docs)
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(s) for s in self.strings])
        self.cross_encoder = get_cross_encoder()

    # (a) dense: cosine similarity = 1 - Chroma cosine distance
    def _dense_all(self, query, where=None):
        """Every document scored, sorted by similarity with ties broken by doc_id, so the ranking is the same on
        every run (the HNSW index alone returns tied documents in no fixed order)."""
        q = self.embedder.encode([query])[0].tolist()
        res = self.col.query(query_embeddings=[q], n_results=len(self.docs), where=where)
        hits = [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
        return sorted(hits, key=lambda t: (-round(t[1], 9), t[0]))

    def dense(self, query, n=TOP_N, where=None):
        """Like BM25, only documents with a positive similarity count as retrieved: a policy that shares nothing
        with the question (similarity 0) is not a match, whatever position a tie-break would give it."""
        return [h for h in self._dense_all(query, where) if h[1] > 1e-9][:n]

    def top_similarity(self, query):
        """Highest dense cosine similarity (0 if nothing matches); used by the threshold guardrail."""
        hits = self._dense_all(query)
        return float(hits[0][1]) if hits else 0.0

    # (b) BM25 over letters-and-digits tokens; only documents with a positive score are returned
    def bm25_search(self, query, n=TOP_N):
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], self.ids[j]))
        return [(self.ids[j], float(scores[j])) for j in order if scores[j] > 0][:n]

    # (c) hybrid: reciprocal rank fusion of the two top-10 lists
    def hybrid(self, query, n=TOP_N):
        fused = {}
        for ranking in (self.dense(query, TOP_N), self.bm25_search(query, TOP_N)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:n]

    # (d) hybrid top 10 re-ordered by a cross-encoder (falls back to the hybrid order if unavailable)
    def rerank(self, query, n=TOP_N):
        cands = self.hybrid(query, TOP_N)
        if self.cross_encoder is None:
            return cands[:n]
        scores = self.cross_encoder.predict([(query, indexed_string({"doc_id": d, "text": self.text[d]})) for d, _ in cands])
        return sorted(zip([d for d, _ in cands], map(float, scores)), key=lambda t: (-t[1], t[0]))[:n]

    def search(self, name, query, n=TOP_N):
        return {"dense": self.dense, "bm25": self.bm25_search, "hybrid": self.hybrid, "rerank": self.rerank}[name](query, n)


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever()
