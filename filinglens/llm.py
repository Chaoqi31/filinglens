"""Provider-agnostic LLM client.

Both Anthropic and DeepSeek are driven through the same `anthropic` SDK: DeepSeek ships an
Anthropic-compatible endpoint (https://api.deepseek.com/anthropic), so switching providers is
just base_url + key + model. Set LLM_PROVIDER=deepseek (and DEEPSEEK_API_KEY) in .env to switch.
"""

from __future__ import annotations

from functools import lru_cache

import anthropic

from filinglens.config import settings


@lru_cache(maxsize=1)
def get_client() -> anthropic.Anthropic:
    if settings.llm_provider == "deepseek":
        if not settings.deepseek_api_key:
            raise RuntimeError("LLM_PROVIDER=deepseek but DEEPSEEK_API_KEY is empty")
        return anthropic.Anthropic(
            api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url
        )
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is empty")
    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


def complete(
    user: str,
    system: str | None = None,
    *,
    model: str | None = None,
    max_tokens: int = 1024,
    think: bool = False,
) -> str:
    """Single-turn completion. Returns the response text (thinking blocks excluded).

    On DeepSeek, the v4 models think by default (thinking tokens eat the output budget, so
    `max_tokens` must leave room). `think=False` disables it for cheap, fast bulk calls;
    enable it for multi-hop reasoning or LLM-as-judge.
    """
    client = get_client()
    kwargs: dict = {
        "model": model or settings.gen_model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
    }
    if system:
        kwargs["system"] = system
    # Only DeepSeek's endpoint accepts a thinking toggle here; leave Anthropic at its default.
    if settings.llm_provider == "deepseek" and not think:
        kwargs["thinking"] = {"type": "disabled"}
    resp = client.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if b.type == "text")
