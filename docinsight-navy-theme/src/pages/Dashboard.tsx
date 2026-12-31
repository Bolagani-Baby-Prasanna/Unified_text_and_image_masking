import { ArrowRight, ArrowUpRight, CheckCircle2, Clock3, FileText, Plus, UploadCloud } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import StatCard from "../components/StatCard";
import StatusBadge from "../components/StatusBadge";
import { useDocuments } from "../context/DocumentContext";

function formatDate(value: string) {
  return new Date(value).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

export default function Dashboard() {
  const { documents, documentsLoading, documentsError, refreshDocuments, selectDocument } = useDocuments();
  const completed = documents.filter((doc) => doc.status === "completed").length;
  const processing = documents.filter((doc) => doc.status === "processing").length;

  return (
    <>
      <PageHeader eyebrow="OVERVIEW" title="Your workspace" description="A clear view of your documents, analysis activity and latest insights."
        action={<Link to="/upload" className="button button-primary"><Plus size={17} /> Upload document</Link>} />
      {documentsError && <div className="api-error-banner" role="alert"><span>{documentsError}</span><button className="button button-outline button-small" onClick={() => void refreshDocuments()}>Retry</button></div>}
      {documentsLoading && <div className="demo-note" role="status">Loading workspace documents…</div>}
      <section className="welcome-banner">
        <div className="welcome-content"><div className="welcome-kicker"><span className="sparkle">✦</span> MULTIMODAL DOCUMENT UNDERSTANDING</div>
          <h2>Turn complex documents<br />into clear insights.</h2>
          <p>Extract information, understand document structure, and ask questions with AI-assisted document analysis.</p>
          <Link to="/upload" className="button button-white">Analyze a document <ArrowRight size={16} /></Link>
        </div>
        <div className="welcome-art" aria-hidden="true"><div className="art-orbit orbit-one" /><div className="art-orbit orbit-two" /><div className="art-doc"><FileText size={66} /><span /><span /><span /></div><div className="art-chip chip-one">TEXT</div><div className="art-chip chip-two">IMAGE</div><div className="art-chip chip-three">LAYOUT</div></div>
      </section>
      <div className="section-heading"><div><h2>Workspace overview</h2><p>Activity across your documents</p></div><Link to="/library" className="text-link">View library <ArrowUpRight size={15} /></Link></div>
      <section className="stats-grid">
        <StatCard label="Total documents" value={documents.length} note="In your workspace" icon={FileText} tone="purple" />
        <StatCard label="Analyzed" value={completed} note="Successfully completed" icon={CheckCircle2} tone="green" />
        <StatCard label="Processing" value={processing} note="Currently in progress" icon={Clock3} tone="orange" />
        <StatCard label="Pending" value={documents.filter((doc) => doc.status === "uploaded").length} note="Waiting to be analyzed" icon={UploadCloud} tone="blue" />
      </section>
      <section className="content-card recent-card">
        <div className="card-heading"><div><h2>Recent documents</h2><p>Your latest uploads and analysis activity</p></div><Link to="/library" className="text-link">See all <ArrowRight size={15} /></Link></div>
        {documentsLoading ? <div className="empty-state">Loading documents…</div> : documents.length ? <div className="table-wrap"><table><thead><tr><th>DOCUMENT</th><th>TYPE</th><th>UPLOADED</th><th>STATUS</th><th /></tr></thead><tbody>
          {documents.slice(0, 5).map((doc) => <tr key={doc.id}><td><div className="file-cell"><div className="file-icon"><FileText size={17} /></div><div><strong>{doc.name}</strong><small>{(doc.size / 1024).toFixed(0)} KB · {doc.pages} page(s)</small></div></div></td><td>{doc.type}</td><td>{formatDate(doc.uploadedAt)}</td><td><StatusBadge status={doc.status} /></td><td><Link className="row-link" to="/analysis" onClick={() => selectDocument(doc.id)}>Open <ArrowUpRight size={14} /></Link></td></tr>)}
        </tbody></table></div> : <div className="empty-state"><FileText size={30} /><strong>{documentsError ? "Documents could not be loaded" : "No documents yet"}</strong><p>{documentsError ? "Check the backend connection and retry." : "Upload a document to get started."}</p></div>}
      </section>
    </>
  );
}
