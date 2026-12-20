"""Local model backends for Part D, each with the free fallback the brief allows.

- LLM: Qwen/Qwen2.5-0.5B-Instruct through Hugging Face transformers (CPU, greedy decoding).
  Fallback: None -> callers use their deterministic stub (keyword triage, verbatim top policy, overlap judge).
- Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384-d, normalised).
  Fallback: TF-IDF vectors (L2-normalised) fitted on the 18 indexed policy strings, used as the dense stand-in.
- Cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2. Fallback: None -> re-ranked row equals the hybrid row.

Set ZOMATO_FORCE_STUB=1 to skip every download and use the fallbacks (used in tests and the Docker smoke run).
"""
import os
from functools import lru_cache

import numpy as np

LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
EMBED_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _force_stub():
    return os.environ.get("ZOMATO_FORCE_STUB", "0") == "1"


class LocalLLM:
    """Greedy (do_sample=False) generation with a chat template. Deterministic for a given input."""

    def __init__(self, name=LLM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model.eval()

    def generate(self, prompt, max_new_tokens=64):
        messages = [{"role": "user", "content": prompt}]
        # transformers 5.x: apply_chat_template returns a BatchEncoding; ask for a dict and pass it as **inputs.
        inputs = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                              return_dict=True)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm():
    """Return a LocalLLM, or None if the model cannot be downloaded or run (callers then use the stub)."""
    if _force_stub():
        return None
    try:
        return LocalLLM()
    except Exception as exc:  # no network, not enough memory, missing package ...
        print(f"[backends] LLM unavailable ({type(exc).__name__}): using the deterministic stub")
        return None


class SentenceEmbedder:
    kind = f"sentence-transformers ({EMBED_NAME})"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_NAME, device="cpu")

    def fit(self, docs):
        return self

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float64)


class TfidfEmbedder:
    """Dense stand-in when the embedding model cannot be downloaded: TF-IDF with cosine similarity."""
    kind = "TF-IDF stand-in (sentence-embedding model unavailable)"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, sublinear_tf=True)

    def fit(self, docs):
        self.vec.fit(list(docs))
        return self

    def encode(self, texts):
        X = self.vec.transform(list(texts)).toarray().astype(np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms


@lru_cache(maxsize=1)
def get_embedder():
    if not _force_stub():
        try:
            return SentenceEmbedder()
        except Exception as exc:
            print(f"[backends] embedding model unavailable ({type(exc).__name__}): using TF-IDF stand-in")
    return TfidfEmbedder()


@lru_cache(maxsize=1)
def get_cross_encoder():
    if _force_stub():
        return None
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANK_NAME, device="cpu")
    except Exception as exc:
        print(f"[backends] cross-encoder unavailable ({type(exc).__name__}): re-ranked row = hybrid row")
        return None


def backend_summary():
    llm, emb, ce = get_llm(), get_embedder(), get_cross_encoder()
    return {"llm": llm.name if llm else "deterministic stub (no local LLM)",
            "embeddings": emb.kind, "cross_encoder": RERANK_NAME if ce else "unavailable (re-ranked = hybrid)"}
