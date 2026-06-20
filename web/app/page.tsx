"use client";

import { useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "";

const VARIANTS = ["dense", "hybrid", "filter", "decompose", "crag"] as const;
type Variant = (typeof VARIANTS)[number];

// Headline numbers from the eval ablation (baseline dense -> best variant).
const ABLATION = [
  { name: "Answer accuracy", from: "0.09", to: "0.74" },
  { name: "Recall@5", from: "0.39", to: "0.77" },
  { name: "MRR", from: "0.34", to: "0.84" },
];

type AskResponse = {
  answer: string;
  // Backend (modal_app.py /ask) returns `citations` + `ranked`; keep the others as fallbacks.
  citations?: string[];
  ranked?: string[];
  ranked_accessions?: string[];
  hits?: { accession?: string }[];
};

export default function Home() {
  const [question, setQuestion] = useState("");
  const [variant, setVariant] = useState<Variant>("decompose");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AskResponse | null>(null);

  async function ask() {
    const q = question.trim();
    if (!q) return;
    if (!API_BASE) {
      setError(
        "NEXT_PUBLIC_API_URL is not set. Add it to .env.local (see .env.example) and restart the dev server.",
      );
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch(`${API_BASE.replace(/\/$/, "")}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, variant }),
      });

      if (!res.ok) {
        const text = await res.text().catch(() => "");
        throw new Error(
          `Backend returned ${res.status}${text ? `: ${text.slice(0, 300)}` : ""}`,
        );
      }

      const data: AskResponse = await res.json();
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed.");
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      ask();
    }
  }

  const citations =
    result?.citations?.length
      ? result.citations
      : result?.ranked?.length
        ? result.ranked
        : result?.ranked_accessions?.length
          ? result.ranked_accessions
          : (result?.hits ?? [])
              .map((h) => h.accession)
              .filter((a): a is string => Boolean(a));

  return (
    <main>
      <div className="header">
        <h1>FilingLens</h1>
        <p>
          Ask questions over SEC filings. Hybrid retrieval + reranking + query
          decomposition over a BGE-M3 / Qdrant index.
        </p>
      </div>

      <div className="card">
        <label htmlFor="q">Question</label>
        <textarea
          id="q"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="e.g. How did Apple's gross margin change from fiscal 2022 to 2023, and what drove it?"
        />

        <div className="row">
          <div className="field">
            <label htmlFor="variant">Variant</label>
            <select
              id="variant"
              value={variant}
              onChange={(e) => setVariant(e.target.value as Variant)}
            >
              {VARIANTS.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </div>
          <button onClick={ask} disabled={loading || !question.trim()}>
            {loading ? "Asking…" : "Ask"}
          </button>
        </div>

        {error && <div className="error">{error}</div>}
      </div>

      {result && (
        <div className="answer">
          <h2>Answer</h2>
          <div className="answer-body">{result.answer}</div>

          {citations.length > 0 && (
            <>
              <h2 style={{ marginTop: 18 }}>Citations</h2>
              <div className="citations">
                {citations.map((acc) => (
                  <span className="chip" key={acc}>
                    {acc}
                  </span>
                ))}
              </div>
            </>
          )}
        </div>
      )}

      <div className="ablation">
        <h2>Retrieval ablation</h2>
        <p className="sub">Baseline dense retrieval → tuned pipeline.</p>
        <div className="metrics">
          {ABLATION.map((m) => (
            <div className="metric" key={m.name}>
              <div className="name">{m.name}</div>
              <div className="vals">
                <span className="from">{m.from}</span>
                <span className="arrow">→</span>
                <span className="to">{m.to}</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      <p className="foot">
        Backend: <code>POST {"{NEXT_PUBLIC_API_URL}"}/ask</code> · Cmd/Ctrl+Enter
        to submit
      </p>
    </main>
  );
}
