import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { sampleDocuments } from "../data/sampleData";
import type { DocumentRecord } from "../types";

interface DocumentContextValue {
  documents: DocumentRecord[];
  selectedDocument: DocumentRecord | null;
  addDocument: (document: DocumentRecord) => void;
  updateDocument: (id: string, updates: Partial<DocumentRecord>) => void;
  selectDocument: (id: string) => void;
  clearSelection: () => void;
}

const DocumentContext = createContext<DocumentContextValue | undefined>(undefined);
const STORAGE_KEY = "docinsight.documents.v1";

export function DocumentProvider({ children }: { children: ReactNode }) {
  const [documents, setDocuments] = useState<DocumentRecord[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) as DocumentRecord[] : sampleDocuments;
    } catch {
      return sampleDocuments;
    }
  });
  const [selectedId, setSelectedId] = useState<string | null>(documents[0]?.id ?? null);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(documents));
  }, [documents]);

  const value = useMemo<DocumentContextValue>(() => ({
    documents,
    selectedDocument: documents.find((doc) => doc.id === selectedId) ?? null,
    addDocument: (document) => {
      setDocuments((current) => [document, ...current]);
      setSelectedId(document.id);
    },
    updateDocument: (id, updates) => setDocuments((current) =>
      current.map((doc) => doc.id === id ? { ...doc, ...updates } : doc)
    ),
    selectDocument: setSelectedId,
    clearSelection: () => setSelectedId(null)
  }), [documents, selectedId]);

  return <DocumentContext.Provider value={value}>{children}</DocumentContext.Provider>;
}

export function useDocuments() {
  const context = useContext(DocumentContext);
  if (!context) throw new Error("useDocuments must be used within DocumentProvider");
  return context;
}
