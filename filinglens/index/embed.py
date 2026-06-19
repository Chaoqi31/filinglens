"""BGE-M3 embedding — one model produces BOTH dense and learned-sparse vectors.

Using BGE-M3 means we get hybrid retrieval signals (semantic dense + lexical sparse) from a
single self-hosted model, with no separate BM25/SPLADE service. Runs on Apple MPS locally or
a GPU on Modal. Weights cache under HF_HOME (pointed at the Char drive).
"""

from __future__ import annotations

import os
from functools import lru_cache

# Ensure the weight cache lands on the external drive before transformers/HF import.
if os.environ.get("HF_HOME") is None:
    from filinglens.config import settings

    if settings.filinglens_data_dir:
        os.environ["HF_HOME"] = "/Volumes/Char/hf_cache"

MODEL_NAME = "BAAI/bge-m3"
DENSE_DIM = 1024


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=1)
def get_model():
    """Load BGE-M3 once (cached). fp16 on GPU/MPS, fp32 on CPU."""
    from FlagEmbedding import BGEM3FlagModel

    device = _pick_device()
    return BGEM3FlagModel(MODEL_NAME, use_fp16=(device != "cpu"), devices=[device])


def embed_texts(texts: list[str], batch_size: int = 32) -> list[dict]:
    """Embed texts -> list of {dense: list[float], sparse: {indices, values}}.

    sparse comes from BGE-M3 lexical_weights (token_id -> weight); we cast to the
    indices/values shape Qdrant's sparse vectors expect.
    """
    model = get_model()
    out = model.encode(
        texts,
        batch_size=batch_size,
        max_length=1024,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    results: list[dict] = []
    for dense, lexical in zip(out["dense_vecs"], out["lexical_weights"]):
        indices = [int(k) for k in lexical.keys()]
        values = [float(v) for v in lexical.values()]
        results.append(
            {"dense": [float(x) for x in dense], "sparse": {"indices": indices, "values": values}}
        )
    return results


def embed_query(text: str) -> dict:
    """Embed a single query string."""
    return embed_texts([text])[0]
