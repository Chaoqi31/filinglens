"""FilingLens local demo (Streamlit).

Run: uv run streamlit run serving/streamlit_app.py

Ask natural-language questions over SEC 10-K/10-Q filings for the S&P 100. Shows the grounded,
cited answer plus the retrieved sources. Retrieval runs locally (BGE-M3 on MPS + Qdrant),
generation via DeepSeek. The retrieval-variant selector lets you see how hybrid/filter/decompose
change the result — the same ablation the eval measures.
"""

from __future__ import annotations

import streamlit as st

from filinglens.rag import pipeline

st.set_page_config(page_title="FilingLens — SEC Financial RAG", page_icon="🔎", layout="wide")

EXAMPLES = [
    "What was Apple's net income in fiscal year 2024?",
    "By what percentage did NVIDIA's total revenue change from fiscal year 2023 to 2024?",
    "Which company had higher total assets in fiscal year 2024: JPMorgan Chase or Bank of America?",
    "What were Microsoft's total operating expenses in fiscal year 2024?",
]

with st.sidebar:
    st.title("🔎 FilingLens")
    st.caption("Multimodal RAG over SEC 10-K/10-Q filings, evaluated against XBRL ground truth.")
    st.markdown("**Corpus**")
    c1, c2 = st.columns(2)
    c1.metric("Companies", "101")
    c2.metric("Filings", "2,015")
    c1.metric("Chunks", "646k")
    c2.metric("Tokens", "171M")
    st.divider()
    variant = st.radio(
        "Retrieval strategy",
        ["filter", "decompose", "hybrid", "rerank", "dense"],
        index=0,
        help="filter=company-scoped hybrid · decompose=multi-hop fan-out · "
        "hybrid=BM25+dense RRF · dense=baseline",
    )
    st.caption("Tip: use **decompose** for growth / comparison questions.")
    st.divider()
    st.markdown("[GitHub](#) · DeepSeek-V4 generation · BGE-M3 + Qdrant retrieval")

st.title("Ask the filings")
st.caption("Natural-language questions over S&P 100 annual & quarterly reports, with citations.")

ex = st.selectbox("Try an example", ["—"] + EXAMPLES)
default_q = ex if ex != "—" else EXAMPLES[0]
question = st.text_input("Your question", value=default_q)

if st.button("Ask", type="primary"):
    with st.spinner(f"Retrieving ({variant}) + generating…"):
        out = pipeline.run_query(question, variant=variant, k=8, think=True)

    st.markdown("### Answer")
    st.success(out["answer"])

    if out.get("sub_questions") and len(out["sub_questions"]) > 1:
        with st.expander("🧩 Decomposed sub-questions"):
            for sq in out["sub_questions"]:
                st.markdown(f"- {sq}")

    hits = out.get("hits") or []
    if hits:
        st.markdown("### Retrieved sources")
        for h in hits[:6]:
            st.markdown(f"**{h['ticker']} · {h['section']}** · `{h['accession']}`")
            st.caption(h["text"][:320].replace("\n", " "))
    elif out.get("ranked_accessions"):
        st.markdown("### Source filings")
        st.write(", ".join(f"`{a}`" for a in out["ranked_accessions"][:8]))
