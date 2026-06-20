import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FilingLens — SEC filing RAG",
  description:
    "Ask questions over SEC filings. Hybrid retrieval + reranking + query decomposition over a BGE-M3 / Qdrant index.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
