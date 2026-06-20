"""Modal GPU service for the ColQwen2.5 VISUAL retrieval lane (late-interaction multivectors).

The text lane embeds parsed chunks with BGE-M3; this lane instead embeds *rendered page images*
of a filing so charts/tables/layout that survive poorly as text stay queryable. ColQwen2.5 is a
ColBERT-style vision retriever: every page -> a sequence of L2-normalized 128-d token vectors, and
scoring is MaxSim (late interaction) rather than a single cosine. Weights cache in the shared
'filinglens-hf-cache' Volume; `.map()` fans page batches across containers; multivectors stream back
as plain nested lists for the local driver to upsert into a Qdrant MAX_SIM collection.

Driven from a local indexer via `app.run()` (see wiring notes), not `modal run`.
"""

from __future__ import annotations

import modal

# colpali-engine pulls a Qwen2.5-VL backbone via transformers; pin transformers new enough for it.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.49",
        "colpali-engine>=0.3.17,<0.4",
        "pillow",
        "accelerate",
    )
)
app = modal.App("filinglens-colqwen", image=image)
hf_cache = modal.Volume.from_name("filinglens-hf-cache", create_if_missing=True)
# No modal.Secret needed: this lane only embeds images (model from HF cache); the local driver owns
# Qdrant, so no QDRANT_URL / API keys are injected into the container.

# vidore/colqwen2.5-v0.2: latest ColQwen2.5 checkpoint (Apache-2.0, Qwen2.5-VL-3B backbone).
MODEL_NAME = "vidore/colqwen2.5-v0.2"
# ColQwen token vectors are 128-d (model.custom_text_proj: hidden_size -> 128); a page/query is a
# variable-length SEQUENCE of these: one multivector == list[list[float]], shape (seq_len, 128).
MULTIVECTOR_DIM = 128


@app.cls(
    # 3B-param VLM in bf16 (~6 GB weights) + image activations fit on A10G/24 GB at small image
    # batches; bump to "A100" if you raise the per-call image batch or hit CUDA OOM on dense pages.
    gpu="A10G",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=3600,
    max_containers=4,
    scaledown_window=120,
)
class ColQwenEmbedder:
    @modal.enter()
    def load(self) -> None:
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        # bf16 is the reference dtype for these checkpoints on Ampere; "cuda" maps to the A10G.
        self.model = ColQwen2_5.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        self.processor = ColQwen2_5_Processor.from_pretrained(MODEL_NAME)

    def _forward(self, batch) -> list[list[list[float]]]:
        """Run one processed batch through the model -> per-item list of (seq_len, 128) float lists.

        Padding tokens are zeroed by the model's forward (proj * attention_mask), so trailing
        all-zero rows in shorter sequences are dropped to keep MaxSim exact and payloads lean.
        """
        import torch

        batch = {k: v.to(self.model.device) for k, v in batch.items()}
        with torch.no_grad():
            # (batch_size, seq_len, 128), already L2-normalized and mask-zeroed inside forward().
            embs = self.model(**batch)

        out: list[list[list[float]]] = []
        for vec in embs.to(torch.float32).cpu():
            keep = vec.abs().sum(dim=-1) > 0  # drop left/right padding rows (all-zero)
            out.append(vec[keep].tolist())
        return out

    @modal.method()
    def embed_images(self, image_bytes_list: list[bytes]) -> list[list[list[float]]]:
        """Embed rendered page PNGs. Returns one multivector (128-d token vectors) per image."""
        import io

        from PIL import Image

        images = [Image.open(io.BytesIO(b)).convert("RGB") for b in image_bytes_list]
        batch = self.processor.process_images(images)
        return self._forward(batch)

    @modal.method()
    def embed_queries(self, queries: list[str]) -> list[list[list[float]]]:
        """Embed text queries in the same 128-d space. Returns one multivector per query."""
        batch = self.processor.process_queries(queries=queries)
        return self._forward(batch)
