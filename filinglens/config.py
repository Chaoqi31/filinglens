"""Central configuration: env-backed settings, filesystem paths, and SEC/XBRL constants.

Settings load from environment / .env (see .env.example). Committed reference data (the
curated universe) lives in the repo; large downloaded/generated data (filings, XBRL facts,
page images, generated eval sets) is redirectable to an external drive via FILINGLENS_DATA_DIR
so it never fills the main disk.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# --- Repo-local layout (committed reference data) ----------------------------
# config.py lives at <repo>/filinglens/config.py, so repo root is two parents up.
REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_DATA_DIR = REPO_ROOT / "data"
UNIVERSE_DIR = REPO_DATA_DIR / "universe"   # committed ticker lists
SP100_PATH = UNIVERSE_DIR / "sp100.json"
EVAL_RESULTS_DIR = REPO_ROOT / "eval_results"

# --- SEC EDGAR endpoints + limits -------------------------------------------
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
SEC_COMPANYCONCEPT_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik10}/us-gaap/{concept}.json"
)
SEC_RATE_LIMIT_PER_SEC = 8  # official cap is 10/s; stay under to avoid 429 + ~10min IP block

# --- us-gaap concept tags used to auto-generate exact-match numeric eval ------
# (label, concept, unit) — label feeds the question template, unit picks the XBRL unit bucket.
# Labels may repeat across rows to provide fallback tags (first with data wins).
EVAL_CONCEPTS: list[tuple[str, str, str]] = [
    ("total revenue", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
    ("total revenue", "Revenues", "USD"),
    ("net income", "NetIncomeLoss", "USD"),
    ("gross profit", "GrossProfit", "USD"),
    ("operating income", "OperatingIncomeLoss", "USD"),
    ("total assets", "Assets", "USD"),
    ("total liabilities", "Liabilities", "USD"),
    ("stockholders' equity", "StockholdersEquity", "USD"),
    ("cash and cash equivalents", "CashAndCashEquivalentsAtCarryingValue", "USD"),
    ("research and development expense", "ResearchAndDevelopmentExpense", "USD"),
    ("diluted earnings per share", "EarningsPerShareDiluted", "USD/shares"),
]

TARGET_FORMS = ["10-K", "10-Q"]


class Settings(BaseSettings):
    """Environment-backed secrets, model choices, and the external data directory."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    sec_user_agent: str = "FilingLens example@example.com"
    # LLM provider: "anthropic" or "deepseek". DeepSeek exposes an Anthropic-compatible
    # endpoint, so the same `anthropic` SDK works for both — only base_url/key/model change.
    llm_provider: str = "anthropic"
    anthropic_api_key: str = ""
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/anthropic"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    gen_model: str = "claude-haiku-4-5"
    judge_model: str = "claude-haiku-4-5"
    # Large data lives here if set (e.g. an external drive); else repo-local data/.
    filinglens_data_dir: str = ""


settings = Settings()

# --- Large downloaded/generated data (redirectable) --------------------------
DATA_DIR = Path(settings.filinglens_data_dir) if settings.filinglens_data_dir else REPO_DATA_DIR
FILINGS_DIR = DATA_DIR / "filings"      # raw 10-K/10-Q text
FACTS_DIR = DATA_DIR / "facts"          # XBRL companyfacts JSON
PAGES_DIR = DATA_DIR / "pages"          # rendered page images for ColQwen
EVAL_DATA_DIR = DATA_DIR / "eval"       # generated eval sets

for _d in (FILINGS_DIR, FACTS_DIR, PAGES_DIR, EVAL_DATA_DIR, EVAL_RESULTS_DIR, UNIVERSE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
