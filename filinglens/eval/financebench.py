"""External validation on the public FinanceBench benchmark (PatronusAI/financebench).

Our XBRL eval set is self-generated, so it can only confirm we match SEC's own numbers. FinanceBench
is a third-party, human-authored 10-K QA set — running on it checks whether the pipeline generalizes
to questions we did not write. We index only the S&P 100, so we honestly filter to the overlapping
companies (expect a small subset) and grade the free-text answers with an LLM-as-judge.
"""

from __future__ import annotations

import json

from rich.console import Console

from filinglens import llm
from filinglens.config import EVAL_RESULTS_DIR, settings
from filinglens.index import qdrant_store as qs
from filinglens.rag import pipeline

console = Console()
RUNS_DIR = EVAL_RESULTS_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

HF_DATASET = "PatronusAI/financebench"

JUDGE_SYSTEM = (
    "You grade financial-QA answers. Given a question, a gold answer, and a model answer, decide "
    "whether the model answer is consistent with the gold answer (same figure/conclusion, allowing "
    "rounding and unit/wording differences). Reply with exactly YES or NO."
)


def _resolve_ticker(company: str, name_index: list[tuple[str, str]]) -> str | None:
    """Map a FinanceBench company name to a universe ticker (substring either way).

    Reuses `pipeline._name_index()` — `(normalized_name, ticker)` pairs with Inc./Corp. suffixes
    already stripped — so we do not re-derive the universe name normalization here.
    """
    c = (company or "").lower().strip()
    if not c:
        return None
    for nm, tk in name_index:
        if nm == c or nm in c or c in nm:
            return tk
    return None


def _judge(question: str, gold: str, model_answer: str) -> bool:
    """LLM-as-judge: is the model answer consistent with the gold answer? (cheap, no thinking)."""
    user = (
        f"Question: {question}\n\nGold answer: {gold}\n\nModel answer: {model_answer}\n\n"
        "Is the model answer consistent with the gold answer? Reply YES or NO."
    )
    verdict = llm.complete(
        user, system=JUDGE_SYSTEM, model=settings.judge_model, max_tokens=8, think=False
    )
    return verdict.strip().upper().startswith("YES")


def _load_rows() -> list[dict] | None:
    """Load FinanceBench from HuggingFace; return None with guidance if it cannot be loaded."""
    try:
        from datasets import load_dataset

        ds = load_dataset(HF_DATASET, split="train")
        return [dict(r) for r in ds]
    except Exception as exc:  # noqa: BLE001 - dataset may be gated/offline; stay importable
        console.print(f"[red]Could not load {HF_DATASET}: {exc}[/red]")
        console.print(
            "[yellow]FinanceBench is gated/needs auth. Run `huggingface-cli login`, accept the "
            f"dataset terms at https://huggingface.co/datasets/{HF_DATASET}, then retry "
            "(or ensure network access for an offline machine).[/yellow]"
        )
        return None


def evaluate(limit: int = 40, variant: str = "filter") -> dict | None:
    """Score FinanceBench on the indexed-company overlap; write + return the summary.

    Honestly reports `n_total_overlap` (how many FinanceBench rows map to an indexed company) and
    `n_scored` (capped at `limit`). A small overlap is expected — we index only the S&P 100.
    """
    rows = _load_rows()
    if rows is None:
        return None

    name_index = pipeline._name_index()
    indexed = qs.indexed_tickers()

    overlap: list[tuple[dict, str]] = []
    for r in rows:
        tk = _resolve_ticker(str(r.get("company", "")), name_index)
        if tk and tk in indexed:
            overlap.append((r, tk))

    n_total_overlap = len(overlap)
    console.print(
        f"[cyan]{len(rows)} FinanceBench rows; {len(indexed)} indexed companies; "
        f"{n_total_overlap} overlap[/cyan]"
    )
    scored = overlap[:limit] if limit else overlap

    correct = 0
    for i, (r, tk) in enumerate(scored, 1):
        question = str(r.get("question", ""))
        gold = str(r.get("answer", ""))
        try:
            out = pipeline.run_query(question, variant=variant, tickers=[tk])
            ok = _judge(question, gold, out["answer"])
        except Exception as exc:  # noqa: BLE001 - record skip, keep going
            console.print(f"[red]skip {r.get('financebench_id', i)}: {exc}[/red]")
            continue
        correct += int(ok)
        console.print(f"  [{i}/{len(scored)}] {tk} {'OK ' if ok else 'X  '}{question[:70]}")

    n_scored = len(scored)
    result = {
        "n_total_overlap": n_total_overlap,
        "n_scored": n_scored,
        "accuracy": round(correct / n_scored, 4) if n_scored else 0.0,
        "variant": variant,
    }
    out_path = RUNS_DIR / f"financebench_{variant}.json"
    out_path.write_text(json.dumps(result, indent=2))
    console.print(
        f"[green]FinanceBench: {correct}/{n_scored} consistent "
        f"(acc={result['accuracy']}, overlap={n_total_overlap}) -> {out_path}[/green]"
    )
    return result
