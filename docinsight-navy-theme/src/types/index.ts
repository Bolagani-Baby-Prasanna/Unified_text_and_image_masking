export type DocumentStatus = "Uploaded" | "Processing" | "Completed" | "Failed";
export type DocumentKind = "Invoice" | "Receipt" | "Form" | "Resume" | "Report" | "Other";

export interface DocumentRecord {
  id: string;
  name: string;
  type: DocumentKind;
  size: number;
  uploadedAt: string;
  status: DocumentStatus;
  pages: number;
  extractedText?: string;
  summary?: string;
  previewUrl?: string;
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
}
