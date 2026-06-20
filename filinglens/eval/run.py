"""Ablation runner: score a retrieval/generation variant on a reproducible question sample.

Ties the XBRL question bank to the pipeline and the metrics: for each question it retrieves,
generates, scores the answer (exact-match number / percent / choice), and records the ranked
filings vs the gold filing. Writes one results JSON per variant so the ablation table is just a
join over runs. Retrieval metrics + numeric scoring are deterministic (no LLM) — only the answer
generation costs API tokens.
"""

from __future__ import annotations

import json
import random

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
    critic: bool = False,
) -> dict:
    """Run one ablation variant; write + return its metrics.

    By default only scores questions whose companies are actually in the index, so partial
    indexes (e.g. before the full corpus is built) still yield valid metrics.
    """
    from filinglens.config import settings
    from filinglens.index import qdrant_store as qs

    names = _name_map()
    covered = qs.indexed_tickers() if restrict_to_indexed else None
    questions = load_sample(n, seed, covered=covered)
    if covered is not None:
        console.print(f"[cyan]{len(covered)} indexed companies; sampling {len(questions)} questions[/cyan]")

    # critic A/B writes to a separate tag so it doesn't clobber the base variant's run files
    tag = f"{variant}_critic" if critic else variant
    # Resumable: per-question results to a jsonl so a killed long run continues, not restarts.
    progress_path = RUNS_DIR / f"{tag}_progress.jsonl"
    done: dict[str, dict] = {}
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    if done:
        console.print(f"[yellow]resuming {variant}: {len(done)} already scored[/yellow]")

    with progress_path.open("a") as pf:
        for q in track(questions, description=f"eval [{variant}]"):
            if q["id"] in done:
                continue
            tks = None
            if variant.startswith("filter") or variant in ("decompose", "crag", "hyde", "router"):
                tks = q["company"] if isinstance(q["company"], list) else [q["company"]]
            try:
                out = pipeline.run_query(
                    q["question"], variant=variant, k=k, think=think, tickers=tks, critic=critic
                )
            except Exception as exc:  # noqa: BLE001 - record skip, keep going
                console.print(f"[red]skip {q['id']}: {exc}[/red]")
                continue
            ans = q["answer"]
            gold_name = names.get(str(ans["value"]), "") if ans["kind"] == "choice" else ""
            score = metrics.score_answer(out["answer"], ans, gold_name=gold_name)
            rec = {
                "id": q["id"],
                "type": q["type"],
                "correct": bool(score["correct"]),
                "ranked": out["ranked_accessions"],
                "gold": sorted(set(q["gold_accns"])),
            }
            pf.write(json.dumps(rec) + "\n")
            pf.flush()
            done[q["id"]] = rec

    sample = [done[q["id"]] for q in questions if q["id"] in done]
    retrieval = [(r["ranked"], set(r["gold"])) for r in sample]
    correct = sum(int(r["correct"]) for r in sample)
    total = len(sample)
    by_type = {}
    for r in sample:
        bt = by_type.setdefault(r["type"], {"n": 0, "correct": 0})
        bt["n"] += 1
        bt["correct"] += int(r["correct"])

    result = {
        "variant": tag,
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
    out_path = RUNS_DIR / f"{tag}.json"
    out_path.write_text(json.dumps(result, indent=2))
    console.print(f"[green]{tag}: answer_acc={result['answer_accuracy']} "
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
