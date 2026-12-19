import type { AskResponse, DocumentRecord } from "../types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api";
export const USE_MOCK_DATA = (import.meta.env.VITE_USE_MOCK_DATA ?? "true") === "true";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function uploadDocument(file: File): Promise<DocumentRecord> {
  const body = new FormData();
  body.append("file", file);
  return request<DocumentRecord>("/documents/upload", { method: "POST", body });
}

export async function getDocumentResults(id: string): Promise<Partial<DocumentRecord>> {
  return request<Partial<DocumentRecord>>(`/documents/${id}/results`);
}

export async function askDocumentQuestion(id: string, question: string): Promise<AskResponse> {
  return request<AskResponse>(`/documents/${id}/questions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question })
  });
}
