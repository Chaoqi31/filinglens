# FilingLens — web frontend

A minimal Next.js (App Router, TypeScript) UI for the FilingLens SEC-filing RAG
backend. One page: type a question, pick a retrieval variant, hit **Ask**. The
app `POST`s to the Modal `/ask` endpoint and renders the grounded answer plus
the citation accessions. A static panel shows the headline retrieval ablation.

## Prerequisites

- Node.js 18.18+ (Node 20 LTS recommended)
- A deployed FilingLens Modal backend exposing `POST /ask`, which accepts
  `{ "question": string, "variant": string }` and returns
  `{ "answer": string, "ranked_accessions": string[], "hits": [...] }`.

## Configure

```bash
cp .env.example .env.local
```

Set `NEXT_PUBLIC_API_URL` to the **base** URL of the Modal backend, **without**
the trailing `/ask` (the app appends `/ask` itself). After `modal deploy`, Modal
prints a URL such as `https://<workspace>--filinglens-api.modal.run`.

```
NEXT_PUBLIC_API_URL="https://your-workspace--filinglens-api.modal.run"
```

`NEXT_PUBLIC_*` vars are inlined at build time, so restart the dev server (or
rebuild) after changing it.

## Run locally

```bash
npm install
npm run dev      # http://localhost:3000
```

Production build:

```bash
npm run build
npm run start
```

## Deploy to Vercel

1. Push this repo to GitHub.
2. In Vercel, **New Project** → import the repo.
3. Set the **Root Directory** to `web/` (this app lives in a subdirectory of the
   monorepo).
4. Framework preset auto-detects as **Next.js**. Leave build/output defaults.
5. Under **Settings → Environment Variables**, add:
   - `NEXT_PUBLIC_API_URL` = your Modal base URL (no trailing `/ask`).
6. **Deploy.** Changing the env var later requires a redeploy, since
   `NEXT_PUBLIC_*` is baked in at build time.

Or with the Vercel CLI from inside `web/`:

```bash
vercel              # link & deploy a preview
vercel --prod       # production deploy
# set the env var once (or in the dashboard):
vercel env add NEXT_PUBLIC_API_URL
```

## CORS

The browser calls the Modal endpoint directly. The backend's `/ask` route must
send permissive CORS headers (`Access-Control-Allow-Origin`) and handle the
preflight `OPTIONS` request, or requests from the Vercel origin will fail. This
is a backend concern, not configured here.

## Notes

- No UI framework — plain CSS in `app/globals.css`.
- Variants exposed: `dense`, `hybrid`, `filter`, `decompose` (default), `crag`.
- Cmd/Ctrl+Enter submits the question.
