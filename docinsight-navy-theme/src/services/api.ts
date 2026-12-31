import type { AskResponse, DocumentKind, DocumentMetadata, DocumentRecord, ProcessingStatus } from "../types";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api/v1").replace(/\/+$/, "");

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    throw new Error(await getResponseError(response));
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function formatResponseError(body: string, status: number): string {
  if (body) {
    try {
      const parsed: unknown = JSON.parse(body);
      if (typeof parsed === "object" && parsed !== null && "detail" in parsed) {
        const detail = parsed.detail;
        if (typeof detail === "string") return detail;
        if (Array.isArray(detail)) return detail.map((item) => typeof item === "object" && item !== null && "msg" in item ? String(item.msg) : String(item)).join(", ");
      }
    } catch {
      return body;
    }
    return body;
  }
  return `Request failed with status ${status}.`;
}

async function getResponseError(response: Response): Promise<string> {
  return formatResponseError(await response.text(), response.status);
}

export function uploadDocument(
  file: File,
  type: DocumentKind,
  title: string,
  onProgress: (progress: number) => void
): Promise<DocumentRecord> {
  const body = new FormData();
  body.append("file", file);
  body.append("type", type);
  body.append("title", title);
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/documents/upload`);
    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100));
    });
    xhr.addEventListener("load", () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new Error(formatResponseError(xhr.responseText, xhr.status)));
        return;
      }
      try {
        resolve(JSON.parse(xhr.responseText) as DocumentRecord);
      } catch {
        reject(new Error("The server returned an invalid upload response."));
      }
    });
    xhr.addEventListener("error", () => reject(new Error("Could not reach the document service.")));
    xhr.addEventListener("abort", () => reject(new Error("The upload was cancelled.")));
    xhr.send(body);
  });
}

export async function listDocuments(): Promise<DocumentRecord[]> {
  const pageSize = 100;
  const documents: DocumentRecord[] = [];
  for (let skip = 0; ; skip += pageSize) {
    const page = await request<DocumentRecord[]>(`/documents?skip=${skip}&limit=${pageSize}`);
    documents.push(...page);
    if (page.length < pageSize) return documents;
  }
}

export async function getDocument(id: string): Promise<DocumentRecord> {
  return request<DocumentRecord>(`/documents/${encodeURIComponent(id)}`);
}

export async function getDocumentMetadata(id: string): Promise<DocumentMetadata> {
  return request<DocumentMetadata>(`/documents/${encodeURIComponent(id)}/metadata`);
}

export async function getDocumentStatus(id: string): Promise<ProcessingStatus> {
  return request<ProcessingStatus>(`/documents/${encodeURIComponent(id)}/status`);
}

export function getDocumentFileUrl(id: string): string {
  return `${API_BASE_URL}/documents/${encodeURIComponent(id)}/file`;
}

export async function getDocumentFile(id: string): Promise<Blob> {
  const response = await fetch(getDocumentFileUrl(id));
  if (!response.ok) throw new Error(await getResponseError(response));
  return response.blob();
}

export async function removeDocument(id: string): Promise<void> {
  await request<void>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
}

export async function getDocumentResults(id: string): Promise<Partial<DocumentRecord>> {
  return request<Partial<DocumentRecord>>(`/documents/${encodeURIComponent(id)}/analysis`);
}

export async function askDocumentQuestion(id: string, question: string): Promise<AskResponse> {
  return request<AskResponse>(`/documents/${encodeURIComponent(id)}/questions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question })
  });
}
