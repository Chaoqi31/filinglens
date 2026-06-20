"""Post-generation grounding check (a lightweight critic).

Generation can state a confident figure that isn't actually in the retrieved context. The critic
runs one cheap LLM call to verify the answer's key number is supported by the cited chunks; if not,
it abstains. It trades a few unverifiable-but-correct answers for fewer confident-wrong ones
(precision over recall). To avoid punishing correct answers, the prompt explicitly accepts the same
unit scaling the numeric scorer does (a value in thousands/millions is the same value).
"""

from __future__ import annotations

from filinglens import llm
from filinglens.rag import generate

CRITIC_SYS = (
    "You verify whether an answer is grounded in retrieved SEC-filing excerpts. Reply with exactly "
    "one word: GROUNDED if the answer's key figure/claim is supported by the excerpts — accept the "
    "same value at ANY unit scale (2,556 / 2,556,000 / $2.556B are equal) — or UNGROUNDED if the "
    "figure is absent from or contradicts the excerpts. Answer ONLY GROUNDED or UNGROUNDED."
)

ABSTAIN = "Not found in context."


def verify(question: str, answer: str, hits: list[dict]) -> dict:
    """Check the answer is supported by the cited chunks. Returns {grounded: bool, reason: str}."""
    if not answer or answer.strip().lower().startswith("not found"):
        return {"grounded": True, "reason": "abstained"}  # already abstaining; nothing to check
    if not hits:
        return {"grounded": False, "reason": "no context"}
    ctx = generate.format_context(hits)
    out = llm.complete(
        user=f"Question: {question}\n\nExcerpts:\n{ctx}\n\nAnswer: {answer}\n\nVerdict:",
        system=CRITIC_SYS,
        max_tokens=8,
        think=False,
    )
    return {"grounded": "UNGROUNDED" not in out.strip().upper(), "reason": out.strip()[:40]}


def apply(question: str, answer: str, hits: list[dict]) -> str:
    """Return the answer if grounded, else an abstain string."""
    return answer if verify(question, answer, hits)["grounded"] else ABSTAIN
