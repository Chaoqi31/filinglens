"""A/B: does Contextual Retrieval lift retrieval on a company subset?

Compares the baseline collection against `filinglens_contextual` (the same chunks, each prefixed
with an LLM-written situating context) on the eval questions of the contextualized companies, and
reports recall@5 / MRR / answer accuracy for each side. Scoped to a few companies — a clean A/B,
not a corpus-wide claim. Run after `ingest contextual` + embedding into the contextual collection.
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.table import Table

from filinglens.eval import metrics
from filinglens.eval.run import RUNS_DIR, load_sample
from filinglens.index import embed
from filinglens.index import qdrant_store as qs
from filinglens.ingest.contextual import CONTEXTUAL_COLLECTION
from filinglens.rag import generate

console = Console()


def _questions(tset: set[str], n: int | None) -> list[dict]:
    """Eval questions whose companies are ALL within the contextualized subset."""
    rows = load_sample(0, 0, covered=tset)
    rows = [
        q
        for q in rows
        if (q["company"] in tset if isinstance(q["company"], str) else set(q["company"]) <= tset)
    ]
    return rows[:n] if n else rows


def _run(rows: list[dict], name: str, k: int) -> dict:
    """Retrieve + generate against one collection; return recall@5 / MRR / answer accuracy."""
    pairs: list[tuple] = []
    correct = 0
    for q in rows:
        tks = q["company"] if isinstance(q["company"], list) else [q["company"]]
        hits = qs.hybrid_search(embed.embed_query(q["question"]), limit=k, name=name, tickers=tks)
        ranked: list[str] = []
        seen: set[str] = set()
        for h in hits:
            if h["accession"] not in seen:
                seen.add(h["accession"])
                ranked.append(h["accession"])
        ans = generate.answer(q["question"], hits)
        correct += int(metrics.score_answer(ans, q["answer"])["correct"])
        pairs.append((ranked, set(q["gold_accns"])))
    ret = metrics.aggregate_retrieval(pairs)
    return {
        "n": len(rows),
        "answer_acc": round(correct / len(rows), 4) if rows else 0.0,
        "recall@5": round(ret["recall@5"], 4),
        "mrr": round(ret["mrr"], 4),
    }


def evaluate(tickers: list[str], n: int | None = None, k: int = 6) -> dict:
    """A/B baseline vs contextual collection on the subset's questions; write + return the summary."""
    tset = {t.upper() for t in tickers}
    rows = _questions(tset, n)
    console.print(f"[cyan]{len(rows)} questions for {sorted(tset)} — baseline vs contextual[/cyan]")

    base = _run(rows, qs.COLLECTION, k)
    ctx = _run(rows, CONTEXTUAL_COLLECTION, k)

    table = Table(title=f"Contextual Retrieval A/B  {sorted(tset)}  n={len(rows)}")
    table.add_column("collection")
    for col in ("answer_acc", "recall@5", "mrr"):
        table.add_column(col, justify="right")
    table.add_row("baseline", f"{base['answer_acc']}", f"{base['recall@5']}", f"{base['mrr']}")
    table.add_row("contextual", f"{ctx['answer_acc']}", f"{ctx['recall@5']}", f"{ctx['mrr']}")
    console.print(table)

    result = {"tickers": sorted(tset), "n": len(rows), "baseline": base, "contextual": ctx}
    out_path = RUNS_DIR / "contextual_ab.json"
    out_path.write_text(json.dumps(result, indent=2))
    console.print(f"[green]wrote {out_path}[/green]")
    return result
