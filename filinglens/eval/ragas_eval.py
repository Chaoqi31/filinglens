"""RAGAS generation-quality metrics for the RAG pipeline (ragas 0.3 API).

The exact-match numeric eval (eval.run) measures *whether the final number is right*; it says
nothing about *how* the answer was produced. RAGAS adds the orthogonal generation-quality view —
is the answer grounded in the retrieved chunks (faithfulness), on-topic (response relevancy), and
did retrieval surface the right context (context precision/recall vs the gold value). We reuse our
own pipeline + provider LLM as the judge, and a small *local* embedding so response-relevancy costs
no extra API tokens. Coded to ragas 0.3 (SingleTurnSample / EvaluationDataset / evaluator_llm).
"""

from __future__ import annotations

import json
import sys
import types
from math import isnan

from rich.console import Console
from rich.table import Table

# ragas 0.4.x still hard-imports langchain_community.chat_models.vertexai, which langchain-community
# 0.4 (pulled in by langchain-core 1.x / langgraph) removed. We never use Vertex AI — inject a stub
# so `import ragas` succeeds. Must run before any ragas import below.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _vx = types.ModuleType("langchain_community.chat_models.vertexai")
    _vx.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules["langchain_community.chat_models.vertexai"] = _vx

from filinglens.config import settings
from filinglens.eval.run import RUNS_DIR, load_sample
from filinglens.index import qdrant_store as qs
from filinglens.rag import pipeline

console = Console()

# Local sentence-embedding for ResponseRelevancy only (faithfulness/precision/recall are
# LLM-only). Small + local => no extra embedding-API spend; bge-small matches the repo's BGE family.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Map metric instance .name -> the key we report. Kept explicit so a ragas rename surfaces loudly.
METRIC_KEYS = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
}


def _evaluator_llm():
    """Wrap our provider's chat model as a ragas evaluator LLM (provider-agnostic).

    DeepSeek speaks the Anthropic API, so the same ChatAnthropic client drives both — only
    base_url/key/model differ. Anthropic uses judge_model; DeepSeek reuses gen_model (its base_url
    has no separate judge tier).
    """
    from langchain_anthropic import ChatAnthropic
    from ragas.llms import LangchainLLMWrapper

    if settings.llm_provider == "deepseek":
        chat = ChatAnthropic(
            model=settings.gen_model,
            base_url=settings.deepseek_base_url,
            api_key=settings.deepseek_api_key,
            max_tokens=1024,
            timeout=120,
        )
    else:
        chat = ChatAnthropic(
            model=settings.judge_model, api_key=settings.anthropic_api_key, max_tokens=1024,
        )
    return LangchainLLMWrapper(chat)


def _evaluator_embeddings():
    """Local HuggingFace embedding (bge-small) wrapped for ragas — no embedding-API cost."""
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBED_MODEL))


def _build_samples(variant: str, n: int, k: int, seed: int):
    """Run the pipeline over an indexed-coverage sample and shape ragas SingleTurnSamples."""
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

    covered = qs.indexed_tickers()
    questions = load_sample(n, seed, covered=covered)
    console.print(
        f"[cyan]{len(covered)} indexed companies; building {len(questions)} ragas samples "
        f"[{variant}][/cyan]"
    )

    samples = []
    for q in questions:
        tks = None
        if variant.startswith("filter") or variant == "decompose":
            tks = q["company"] if isinstance(q["company"], list) else [q["company"]]
        try:
            out = pipeline.run_query(q["question"], variant=variant, k=k, tickers=tks)
        except Exception as exc:  # noqa: BLE001 - skip one bad question, keep the batch
            console.print(f"[red]skip {q['id']}: {exc}[/red]")
            continue
        samples.append(
            SingleTurnSample(
                user_input=q["question"],
                response=out["answer"],
                retrieved_contexts=[h["text"] for h in out["hits"]],
                reference=str(q["answer"]["value"]),
            )
        )
    return EvaluationDataset(samples=samples)


def _means(result) -> dict[str, float]:
    """nan-aware per-metric mean from ragas' per-sample scores (failed samples score NaN)."""
    means: dict[str, float] = {}
    for raw_name, key in METRIC_KEYS.items():
        vals = [
            s[raw_name]
            for s in result.scores
            if raw_name in s and s[raw_name] is not None and not isnan(float(s[raw_name]))
        ]
        means[key] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return means


def evaluate(variant: str = "filter", n: int = 20, k: int = 6, seed: int = 0) -> dict:
    """Score `variant` on `n` questions with the 4 RAGAS metrics; write + return the means."""
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    dataset = _build_samples(variant, n, k, seed)
    evaluator_llm = _evaluator_llm()
    evaluator_emb = _evaluator_embeddings()
    judge = settings.gen_model if settings.llm_provider == "deepseek" else settings.judge_model
    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_emb),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]

    result = ragas_evaluate(dataset=dataset, metrics=metrics, show_progress=True)
    means = _means(result)

    report = {
        "variant": variant,
        "provider": settings.llm_provider,
        "judge_model": judge,
        "embed_model": EMBED_MODEL,
        "n": len(dataset),
        "k": k,
        "seed": seed,
        **means,
    }
    out_path = RUNS_DIR / f"ragas_{variant}.json"
    out_path.write_text(json.dumps(report, indent=2))

    table = Table(title=f"RAGAS [{variant}]  n={report['n']}")
    table.add_column("metric")
    table.add_column("mean", justify="right")
    for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        table.add_row(key, f"{means[key]:.4f}")
    console.print(table)
    console.print(f"[green]wrote {out_path}[/green]")
    return report
