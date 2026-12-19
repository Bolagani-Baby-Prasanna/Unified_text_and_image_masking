import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { listDocuments, removeDocument as removeDocumentRequest } from "../services/api";
import type { DocumentRecord } from "../types";

interface DocumentContextValue {
  documents: DocumentRecord[];
  selectedDocument: DocumentRecord | null;
  documentsLoading: boolean;
  documentsError: string | null;
  addDocument: (document: DocumentRecord) => void;
  selectDocument: (id: string) => void;
  clearSelection: () => void;
  refreshDocuments: () => Promise<void>;
  deleteDocument: (id: string) => Promise<void>;
}

const DocumentContext = createContext<DocumentContextValue | undefined>(undefined);
const SELECTED_DOCUMENT_KEY = "docinsight.selectedDocumentId.v1";

export function DocumentProvider({ children }: { children: ReactNode }) {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(() => localStorage.getItem(SELECTED_DOCUMENT_KEY));
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [documentsError, setDocumentsError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedId) localStorage.setItem(SELECTED_DOCUMENT_KEY, selectedId);
    else localStorage.removeItem(SELECTED_DOCUMENT_KEY);
  }, [selectedId]);

  const refreshDocuments = useCallback(async () => {
    setDocumentsLoading(true);
    setDocumentsError(null);
    try {
      const records = await listDocuments();
      setDocuments(records);
      setSelectedId((current) => current && records.some((document) => document.id === current) ? current : null);
    } catch (error) {
      setDocuments([]);
      setDocumentsError(error instanceof Error ? error.message : "Could not load documents.");
    } finally {
      setDocumentsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshDocuments();
  }, [refreshDocuments]);

  const addDocument = useCallback((document: DocumentRecord) => {
    setDocuments((current) => [document, ...current.filter((item) => item.id !== document.id)]);
    setSelectedId(document.id);
    setDocumentsError(null);
  }, []);
  const selectDocument = useCallback((id: string) => setSelectedId(id), []);
  const clearSelection = useCallback(() => setSelectedId(null), []);
  const deleteDocument = useCallback(async (id: string) => {
    await removeDocumentRequest(id);
    setDocuments((current) => current.filter((document) => document.id !== id));
    setSelectedId((current) => current === id ? null : current);
  }, []);

  const value = useMemo<DocumentContextValue>(() => ({
    documents,
    selectedDocument: documents.find((doc) => doc.id === selectedId) ?? null,
    documentsLoading,
    documentsError,
    addDocument,
    selectDocument,
    clearSelection,
    refreshDocuments,
    deleteDocument
  }), [addDocument, clearSelection, deleteDocument, documents, documentsError, documentsLoading, refreshDocuments, selectedId, selectDocument]);

  return <DocumentContext.Provider value={value}>{children}</DocumentContext.Provider>;
}

export function useDocuments() {
  const context = useContext(DocumentContext);
  if (!context) throw new Error("useDocuments must be used within DocumentProvider");
  return context;
}
