# DocInsight AI – Frontend

React + TypeScript + Vite frontend for DocInsight AI, integrated with its FastAPI document service.

## Requirements
- Node.js 18.18+ (Node.js 20 LTS recommended)
- npm

## Run locally
```bash
npm install
npm run dev
```
Open http://localhost:5173

## Production build
```bash
npm run build
npm run preview
```

## Backend integration
The frontend uses the shared API client in `src/services/api.ts`. Configure the backend base URL in `.env` using `.env.example`:
```env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

Run the FastAPI service from the repository's `backend/` directory. The implemented API and future AI-module contracts are documented in [`../docs/API_CONTRACT.md`](../docs/API_CONTRACT.md). Upload, preview, library, and dashboard data use the backend. Analysis, summaries, and Q&A remain interfaces for future AI integrations and do not generate demo answers.

## Folder structure
```text
src/
  components/      reusable UI components
  context/         API-loaded documents and selected-document persistence
  data/            legacy sample data (not used as API results)
  pages/           dashboard, upload, preview, analysis, summary, Q&A, library
  services/        API client and integration boundary
  types/           shared TypeScript contracts
  App.tsx
  main.tsx
  styles.css
```


The existing dark navy/cyan theme and page layouts are retained. OCR, LayoutLMv3 inference, summarization, and document Q&A require the separate modules described in the API contract.
