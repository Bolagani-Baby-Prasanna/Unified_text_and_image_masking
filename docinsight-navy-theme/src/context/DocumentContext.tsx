import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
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
    const savedDocuments = documents.map(({ file: _file, ...document }) => document);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(savedDocuments));
  }, [documents]);

  const addDocument = useCallback((document: DocumentRecord) => {
    setDocuments((current) => [document, ...current]);
    setSelectedId(document.id);
  }, []);
  const updateDocument = useCallback((id: string, updates: Partial<DocumentRecord>) => {
    setDocuments((current) => current.map((doc) => doc.id === id ? { ...doc, ...updates } : doc));
  }, []);
  const selectDocument = useCallback((id: string) => setSelectedId(id), []);
  const clearSelection = useCallback(() => setSelectedId(null), []);

  const value = useMemo<DocumentContextValue>(() => ({
    documents,
    selectedDocument: documents.find((doc) => doc.id === selectedId) ?? null,
    addDocument,
    updateDocument,
    selectDocument,
    clearSelection
  }), [addDocument, clearSelection, documents, selectedId, selectDocument, updateDocument]);

  return <DocumentContext.Provider value={value}>{children}</DocumentContext.Provider>;
}

export function useDocuments() {
  const context = useContext(DocumentContext);
  if (!context) throw new Error("useDocuments must be used within DocumentProvider");
  return context;
}
