import { useMemo, useState } from "react";
import { FileText, Search, SlidersHorizontal, Trash2, UploadCloud } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import StatusBadge from "../components/StatusBadge";
import { useDocuments } from "../context/DocumentContext";

export default function Library() {
  const { documents, documentsLoading, documentsError, refreshDocuments, selectDocument, deleteDocument } = useDocuments();
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("All statuses");
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState("");
  const filtered = useMemo(() => documents.filter((doc) =>
    doc.name.toLowerCase().includes(search.toLowerCase()) &&
    (status === "All statuses" || doc.status === status)
  ), [documents, search, status]);

  async function removeDocument(id: string, name: string) {
    if (!window.confirm(`Delete "${name}" and its stored file? This cannot be undone.`)) return;
    setDeletingId(id);
    setDeleteError("");
    try {
      await deleteDocument(id);
    } catch (error) {
      setDeleteError(error instanceof Error ? error.message : "The document could not be deleted.");
    } finally {
      setDeletingId(null);
    }
  }

  return <>
    <PageHeader eyebrow="YOUR WORKSPACE" title="Document library" description="Browse, search and reopen documents in your workspace."
      action={<Link to="/upload" className="button button-primary"><UploadCloud size={16} /> Upload document</Link>} />
    <section className="content-card library-card">
      <div className="library-toolbar"><div className="library-search"><Search size={17} /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by document name..." /></div><div className="filter-select"><SlidersHorizontal size={16} /><select value={status} onChange={(e) => setStatus(e.target.value)}><option>All statuses</option><option value="completed">Completed</option><option value="processing">Processing</option><option value="uploaded">Uploaded</option><option value="failed">Failed</option></select></div></div>
      {documentsError && <div className="api-error-banner" role="alert"><span>{documentsError}</span><button className="button button-outline button-small" onClick={() => void refreshDocuments()}>Retry</button></div>}
      {deleteError && <div className="form-error" role="alert">{deleteError}</div>}
      {documentsLoading ? <div className="empty-state">Loading documents…</div> : filtered.length ? <div className="table-wrap"><table><thead><tr><th>DOCUMENT</th><th>TYPE</th><th>SIZE</th><th>STATUS</th><th>UPLOADED</th><th>ACTIONS</th></tr></thead><tbody>{filtered.map((doc) => <tr key={doc.id}><td><div className="file-cell"><div className="file-icon"><FileText size={17} /></div><div><strong>{doc.name}</strong><small>{doc.id}</small></div></div></td><td>{doc.type}</td><td>{(doc.size / 1024).toFixed(0)} KB</td><td><StatusBadge status={doc.status} /></td><td>{new Date(doc.uploadedAt).toLocaleDateString()}</td><td><div className="library-row-actions"><Link to="/analysis" className="row-link" onClick={() => selectDocument(doc.id)}>Open</Link><Link to="/preview" className="row-link" onClick={() => selectDocument(doc.id)}>Preview</Link><button className="delete-document-button" onClick={() => void removeDocument(doc.id, doc.name)} disabled={deletingId === doc.id} aria-label={`Delete ${doc.name}`} title="Delete document"><Trash2 size={15} /></button></div></td></tr>)}</tbody></table></div> : <div className="empty-state"><FileText size={32} /><strong>{documentsError ? "Documents could not be loaded" : "No matching documents"}</strong><p>{documentsError ? "Check the backend connection and retry." : "Try changing your search or filters."}</p></div>}
    </section>
  </>;
}
