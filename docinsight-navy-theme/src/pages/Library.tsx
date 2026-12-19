import { useMemo, useState } from "react";
import { FileText, Search, SlidersHorizontal, UploadCloud } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import StatusBadge from "../components/StatusBadge";
import { useDocuments } from "../context/DocumentContext";

export default function Library() {
  const { documents, selectDocument } = useDocuments();
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("All statuses");
  const filtered = useMemo(() => documents.filter((doc) =>
    doc.name.toLowerCase().includes(search.toLowerCase()) &&
    (status === "All statuses" || doc.status === status)
  ), [documents, search, status]);

  return <>
    <PageHeader eyebrow="YOUR WORKSPACE" title="Document library" description="Browse, search and reopen documents in your workspace."
      action={<Link to="/upload" className="button button-primary"><UploadCloud size={16} /> Upload document</Link>} />
    <section className="content-card library-card">
      <div className="library-toolbar"><div className="library-search"><Search size={17} /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by document name..." /></div><div className="filter-select"><SlidersHorizontal size={16} /><select value={status} onChange={(e) => setStatus(e.target.value)}><option>All statuses</option><option>Completed</option><option>Processing</option><option>Uploaded</option><option>Failed</option></select></div></div>
      {filtered.length ? <div className="table-wrap"><table><thead><tr><th>DOCUMENT</th><th>TYPE</th><th>SIZE</th><th>STATUS</th><th>UPLOADED</th><th /></tr></thead><tbody>{filtered.map((doc) => <tr key={doc.id}><td><div className="file-cell"><div className="file-icon"><FileText size={17} /></div><div><strong>{doc.name}</strong><small>{doc.id}</small></div></div></td><td>{doc.type}</td><td>{(doc.size / 1024).toFixed(0)} KB</td><td><StatusBadge status={doc.status} /></td><td>{new Date(doc.uploadedAt).toLocaleDateString()}</td><td><Link to="/analysis" className="row-link" onClick={() => selectDocument(doc.id)}>Open</Link><Link to="/preview" className="row-link preview-row-link" onClick={() => selectDocument(doc.id)}>Preview</Link></td></tr>)}</tbody></table></div> : <div className="empty-state"><FileText size={32} /><strong>No matching documents</strong><p>Try changing your search or filters.</p></div>}
    </section>
  </>;
}
