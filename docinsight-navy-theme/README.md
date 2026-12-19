# DocInsight AI – Frontend

React + TypeScript + Vite frontend scaffold for the DocInsight AI demonstration application.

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

## Current implementation status
This is a frontend prototype. Upload, navigation, local document history, sample analysis, summary, and Q&A interactions work in the browser. **OCR, LayoutLMv3 inference, real summarization, real document-grounded Q&A, and MongoDB persistence are not connected yet.** The UI clearly labels sample outputs.

## Connect the existing repository
1. Download and extract this project.
2. Copy the contents of this folder into your repository's `frontend/` directory (or repository root if it is a frontend-only repo).
3. Commit and push:
```bash
git add .
git commit -m "Add DocInsight AI React TypeScript frontend"
git push
```

If your repository already contains a frontend setup, do not overwrite its package configuration blindly. Merge the `src/` files and dependencies into the existing project.

## Backend integration
Set `.env` using `.env.example`:
```env
VITE_API_BASE_URL=http://localhost:8000/api
VITE_USE_MOCK_DATA=false
```
The API service is in `src/services/api.ts`. Update endpoint paths and response types there to match the FastAPI team's agreed contract. The app currently uses mock mode by default.

## Suggested backend contract
- `POST /documents/upload` – multipart file upload
- `POST /documents/{id}/process` – start processing
- `GET /documents/{id}/status` – processing status
- `GET /documents/{id}/results` – extracted text and summary
- `POST /documents/{id}/questions` – document-grounded Q&A
- `GET /documents` – document history

## Folder structure
```text
src/
  components/      reusable UI components
  context/         document state and browser persistence
  data/            clearly marked sample data
  pages/           dashboard, upload, analysis, summary, Q&A, library, system
  services/        API client and integration boundary
  types/           shared TypeScript contracts
  App.tsx
  main.tsx
  styles.css
```


## UI updates in this revision

- Updated the interface to a teal-and-white visual theme.
- Removed the System Information navigation item and the AI Pipeline card from the sidebar.
- Added an **Analyze document** action to the upload page, with selected-file feedback and a preparation state.
- Improved hover, focus, loading, and responsive interactions.

The Analyze document action currently adds the selected file to the local demo workspace and opens the analysis page. OCR, LayoutLMv3 inference, summarization, and question answering still require backend integration.
