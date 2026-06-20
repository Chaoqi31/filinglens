"""Modal FastAPI ASGI app — serves the FilingLens RAG pipeline (scale-to-zero).

The whole retrieval+generation pipeline is heavy: it loads BGE-M3 (torch, ~2GB weights) for
query embedding and, depending on variant, a cross-encoder reranker, plus it calls out to
Qdrant and an LLM. That cannot live on Vercel (no GPU, short timeouts). So the long compute
runs here on a Modal GPU container that scales to zero when idle; the Vercel frontend just
POSTs to this HTTPS endpoint.

Conventions copied from filinglens.serving.modal_embed / filinglens.index.build:
  - Modal App + GPU=A10G (BGE-M3 fp16 fits comfortably, cheaper than A100 for this load).
  - The BGE-M3 / reranker weights cache in the shared `filinglens-hf-cache` Volume, mounted at
    the default HF cache path (/root/.cache/huggingface) so a warm/cold container reuses weights.
  - API keys + the (remote) Qdrant URL are injected via a modal.Secret as env vars; the repo's
    pydantic `Settings` reads them straight from the environment, so no code changes are needed.

Modal can't reach a localhost Qdrant, so the secret MUST point QDRANT_URL at a reachable
instance (Qdrant Cloud / a tunneled host). See `make-secrets` notes at the bottom of this file.

Run (dev, hot-reload):   modal serve filinglens/serving/modal_app.py
Deploy (prod):           modal deploy filinglens/serving/modal_app.py
"""

from __future__ import annotations

from pathlib import Path

import modal

# Repo root = <repo>/filinglens/serving/modal_app.py -> three parents up.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Build the serving image: pip-install the runtime deps (the `ml` extra's torch / FlagEmbedding /
# sentence-transformers, plus the lightweight retrieval/generation clients and the serving extra's
# fastapi + langgraph), then mount the `filinglens` package itself. We do NOT `pip install .` —
# the package is pure-Python and `add_local_python_source` drops it onto /root (on PYTHONPATH), so
# `import filinglens` resolves with zero build step and code edits redeploy instantly.
image = (
    modal.Image.debian_slim(python_version="3.11")
    # Default HF cache path is /root/.cache/huggingface; pin it so the mounted Volume holds the
    # BGE-M3 / reranker weights regardless of the repo's MPS-era HF_HOME default. Set before the
    # add_local_* layers (no build steps may follow those).
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .pip_install(
        # core retrieval + generation clients (kept in sync with pyproject base deps)
        "httpx>=0.27",
        "pydantic>=2.7",
        "pydantic-settings>=2.3",
        "python-dotenv>=1.0",
        "tenacity>=8.3",
        "qdrant-client>=1.12",
        "anthropic>=0.40",
        "pandas>=2.2",
        # heavy ML (the `ml` extra): BGE-M3 dense+sparse embeddings + cross-encoder reranker
        "torch>=2.4",
        "transformers>=4.45",
        "FlagEmbedding>=1.3",
        "sentence-transformers>=3.0",
        "peft",
        "sentencepiece",
        # serving extra: ASGI app + CRAG self-correction graph
        "fastapi>=0.115",
        "langgraph>=0.2",
        "langchain-core>=0.3",
    )
    # data/universe holds the committed ticker list the entity-aware filter (`extract_tickers` ->
    # load_resolved_universe) reads. The package lands at /root/filinglens, so config.REPO_ROOT
    # resolves to /root and it looks for /root/data/universe/sp100_cik.json. Mount it there.
    # (add_local_* layers must come last; no build steps may run after them.)
    .add_local_dir(str(REPO_ROOT / "data" / "universe"), remote_path="/root/data/universe")
    # Mount the importable package onto /root (PYTHONPATH) — no install/build step needed.
    .add_local_python_source("filinglens")
)

app = modal.App("filinglens-serve", image=image)

# Same weights cache Volume the embed/index path already populates — warm starts reuse BGE-M3.
hf_cache = modal.Volume.from_name("filinglens-hf-cache", create_if_missing=True)

# Injected as env vars; pydantic Settings (filinglens.config) reads QDRANT_URL / QDRANT_API_KEY /
# LLM_PROVIDER / ANTHROPIC_API_KEY / DEEPSEEK_API_KEY / GEN_MODEL straight from the environment.
secret = modal.Secret.from_name("filinglens-secrets")


@app.function(
    gpu="A10G",  # BGE-M3 fp16 query embedding; matches modal_embed.py
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[secret],
    timeout=600,            # cold start loads BGE-M3 (+ reranker on first rerank call)
    scaledown_window=120,   # stay warm ~2min between requests, then scale to zero
    max_containers=4,
    min_containers=0,       # scale-to-zero: $0 when idle
)
@modal.concurrent(max_inputs=8)  # one warm container can serve several concurrent /ask calls
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    api = FastAPI(title="FilingLens RAG", version="0.1.0")

    # The Vercel frontend (browser) calls this cross-origin. Allow all origins for the public
    # demo; tighten to the deployed frontend domain in production if desired.
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    class AskRequest(BaseModel):
        question: str
        variant: str = "decompose"  # best demo accuracy (multi-hop fan-out + synthesis)
        k: int = 6

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "filinglens-serve"}

    @api.post("/ask")
    def ask(req: AskRequest) -> dict:
        # Imported inside the function so image build / module import stays light; the heavy
        # BGE-M3 load is lru_cached in embed.get_model(), so it loads once per warm container.
        from filinglens.rag import pipeline

        out = pipeline.run_query(
            req.question,
            variant=req.variant,
            k=req.k,
            think=True,  # multi-hop reasoning for decompose/synthesis quality
        )
        return {
            "answer": out["answer"],
            "citations": out["ranked_accessions"],
            "ranked": out["ranked_accessions"],
            "variant": req.variant,
        }

    return api


@app.function(
    gpu="A10G",
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[secret],
    timeout=600,
)
def warm() -> str:
    """Pre-load BGE-M3 into the weights Volume (optional: `modal run modal_app.py::warm`).

    Useful once after a fresh deploy so the first real /ask doesn't pay the full model download.
    """
    from filinglens.index import embed

    embed.embed_query("warmup: total revenue")
    return "warmed"
