export type DocumentStatus = "uploaded" | "processing" | "completed" | "failed";
export type DocumentKind = "Invoice" | "Receipt" | "Form" | "Resume" | "Report" | "Other";

export interface DocumentRecord {
  id: string;
  name: string;
  type: DocumentKind;
  mimeType: string;
  size: number;
  uploadedAt: string;
  status: DocumentStatus;
  pages: number;
  extractedText?: string;
  summary?: string;
}

export interface DocumentMetadata {
  documentId: string;
  originalFilename: string;
  extension: string;
  mimeType: string;
  width: number | null;
  height: number | null;
  pages: number;
}

export interface ProcessingStatus {
  documentId: string;
  status: DocumentStatus;
  updatedAt: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  source?: string;
}

export interface AskResponse {
  answer: string;
  sourceText?: string;
  citations?: Array<{ page: number; chunkId: string; sourceText?: string }>;
}
