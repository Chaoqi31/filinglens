"""Modal GPU embedding service for BGE-M3.

Local Apple MPS does ~8 chunks/s — too slow for 648k chunks. This runs BGE-M3 on a Modal A100
(scale-to-zero, ~$1 for the full corpus, within free credits). The container caches model
weights in a Modal Volume; `.map()` fans batches across containers. Vectors stream back to the
local driver, which upserts them into the local Qdrant (Modal can't reach localhost).

Usage is driven from filinglens.index.build.build_index_modal (not `modal run`).
"""

from __future__ import annotations

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "FlagEmbedding>=1.3", "peft", "sentencepiece")
)
app = modal.App("filinglens-embed", image=image)
hf_cache = modal.Volume.from_name("filinglens-hf-cache", create_if_missing=True)

DENSE_DIM = 1024


@app.cls(
    gpu="A10G",  # BGE-M3 fp16 fits comfortably; cheaper than A100 for this throughput
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=3600,
    max_containers=4,
    scaledown_window=60,
)
class Embedder:
    @modal.enter()
    def load(self) -> None:
        from FlagEmbedding import BGEM3FlagModel

        self.model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    @modal.method()
    def embed(self, texts: list[str]) -> list[dict]:
        out = self.model.encode(
            texts,
            batch_size=len(texts),
            max_length=1024,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        results: list[dict] = []
        for dense, lexical in zip(out["dense_vecs"], out["lexical_weights"]):
            results.append(
                {
                    "dense": [float(x) for x in dense],
                    "sparse": {
                        "indices": [int(k) for k in lexical.keys()],
                        "values": [float(v) for v in lexical.values()],
                    },
                }
            )
        return results
