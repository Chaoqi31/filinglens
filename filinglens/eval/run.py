"""Ablation runner: score a retrieval/generation variant on a reproducible question sample.

Ties the XBRL question bank to the pipeline and the metrics: for each question it retrieves,
generates, scores the answer (exact-match number / percent / choice), and records the ranked
filings vs the gold filing. Writes one results JSON per variant so the ablation table is just a
join over runs. Retrieval metrics + numeric scoring are deterministic (no LLM) — only the answer
generation costs API tokens.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path

from rich.console import Console
from rich.progress import track

from filinglens.config import EVAL_RESULTS_DIR
from filinglens.eval import metrics
from filinglens.eval.questions import NUMERIC_QUESTIONS_PATH
from filinglens.ingest.universe import load_resolved_universe
from filinglens.rag import pipeline

console = Console()
RUNS_DIR = EVAL_RESULTS_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _name_map() -> dict[str, str]:
    return {c["ticker"]: c["name"] for c in load_resolved_universe()}


def _eligible(q: dict, covered: set[str]) -> bool:
    c = q["company"]
    return (c in covered) if isinstance(c, str) else all(x in covered for x in c)


def load_sample(n: int, seed: int = 0, covered: set[str] | None = None) -> list[dict]:
    rows = [json.loads(line) for line in NUMERIC_QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    if covered is not None:
        rows = [q for q in rows if _eligible(q, covered)]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def run_variant(
    variant: str,
    n: int = 200,
    k: int = 6,
    seed: int = 0,
    think: bool = False,
    stamp: str = "",
    restrict_to_indexed: bool = True,
) -> dict:
    """Run one ablation variant; write + return its metrics.

    By default only scores questions whose companies are actually in the index, so partial
    indexes (e.g. before the full corpus is built) still yield valid metrics.
    """
    from filinglens.index import qdrant_store as qs

    names = _name_map()
    covered = qs.indexed_tickers() if restrict_to_indexed else None
    questions = load_sample(n, seed, covered=covered)
    if covered is not None:
        console.print(f"[cyan]{len(covered)} indexed companies; sampling {len(questions)} questions[/cyan]")
    retrieval: list[tuple[list, set]] = []
    correct = total = 0
    by_type: dict[str, dict] = {}

    for q in track(questions, description=f"eval [{variant}]"):
        # For filter variants, give retrieval the company the question names (eval ground truth).
        tks = None
        if variant.startswith("filter") or variant == "decompose":
            tks = q["company"] if isinstance(q["company"], list) else [q["company"]]
        try:
            out = pipeline.run_query(q["question"], variant=variant, k=k, think=think, tickers=tks)
        except Exception as exc:  # noqa: BLE001 - record skip, keep going
            console.print(f"[red]skip {q['id']}: {exc}[/red]")
            continue
        gold = set(q["gold_accns"])
        retrieval.append((out["ranked_accessions"], gold))

        ans = q["answer"]
        if ans["kind"] == "choice":
            gold_name = names.get(str(ans["value"]), "")
            score = metrics.score_answer(out["answer"], ans, gold_name=gold_name)
        else:
            score = metrics.score_answer(out["answer"], ans)

        total += 1
        ok = bool(score["correct"])
        correct += int(ok)
        bt = by_type.setdefault(q["type"], {"n": 0, "correct": 0})
        bt["n"] += 1
        bt["correct"] += int(ok)

    from filinglens.config import settings

    result = {
        "variant": variant,
        "gen_model": settings.gen_model,
        "provider": settings.llm_provider,
        "n": total,
        "k": k,
        "seed": seed,
        "think": think,
        "stamp": stamp,
        "answer_accuracy": round(correct / total, 4) if total else 0.0,
        "retrieval": {kk: round(vv, 4) for kk, vv in metrics.aggregate_retrieval(retrieval).items()},
        "by_type": {
            t: {"n": v["n"], "accuracy": round(v["correct"] / v["n"], 4)} for t, v in by_type.items()
        },
    }
    out_path = RUNS_DIR / f"{variant}.json"
    out_path.write_text(json.dumps(result, indent=2))
    console.print(f"[green]{variant}: answer_acc={result['answer_accuracy']} "
                  f"recall@5={result['retrieval'].get('recall@5')} -> {out_path}[/green]")
    return result


def ablation_table() -> str:
    """Render a markdown ablation table from all runs written so far."""
    rows = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]
    if not rows:
        return "(no runs yet)"
    header = "| variant | n | answer_acc | recall@5 | mrr | nDCG@10 |\n|---|--|--|--|--|--|"
    lines = [header]
    for r in rows:
        ret = r["retrieval"]
        lines.append(
            f"| {r['variant']} | {r['n']} | {r['answer_accuracy']} | "
            f"{ret.get('recall@5')} | {ret.get('mrr')} | {ret.get('ndcg@10')} |"
        )
    return "\n".join(lines)
