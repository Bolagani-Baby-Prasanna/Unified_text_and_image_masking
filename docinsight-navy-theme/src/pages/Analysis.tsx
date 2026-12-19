import { useMemo } from "react";
import { ArrowDownToLine, BrainCircuit, Copy, FileText, Image as ImageIcon, ScanText, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import StatusBadge from "../components/StatusBadge";
import { useDocuments } from "../context/DocumentContext";

const demoText = "INVOICE\\nInvoice Number: INV-1025\\nDate: 12/12/2026\\nCustomer: John Smith\\nBilling Address: 18 Lake View Road\\nDescription: Consulting services\\nSubtotal: ₹14,000\\nTax: ₹1,400\\nTotal Amount: ₹15,400\\nPayment Terms: Due within 15 days.";

export default function Analysis() {
  const { documents, selectedDocument } = useDocuments();
  const doc = selectedDocument ?? documents.find((item) => item.status === "Completed") ?? documents[0];
  const text = doc?.extractedText ?? (doc?.status === "Completed" ? demoText : "Analysis results will appear here after the backend processing pipeline is connected.");
  const isSample = !doc?.extractedText;
  const copyText = () => navigator.clipboard?.writeText(text);
  const fields = useMemo(() => [
    ["Document type", doc?.type ?? "—"], ["Document ID", doc?.id ?? "—"],
    ["Pages", String(doc?.pages ?? "—")], ["Processing status", doc?.status ?? "—"]
  ], [doc]);

  return (
    <>
      <PageHeader eyebrow="ANALYSIS WORKSPACE" title="Document analysis" description="Review extracted content and multimodal document processing information."
        action={<Link to="/upload" className="button button-primary"><FileText size={16} /> New document</Link>} />
      {!doc ? <div className="content-card empty-state"><FileText size={34} /><strong>No document selected</strong><p>Upload a document to see its analysis.</p><Link to="/upload" className="button button-primary">Upload document</Link></div> : <>
        <div className="document-title-card"><div className="file-icon large"><FileText size={21} /></div><div className="document-title-copy"><h2>{doc.name}</h2><p>{doc.type} · {(doc.size / 1024).toFixed(0)} KB · {doc.pages} page(s)</p></div><StatusBadge status={doc.status} /></div>
        {isSample && <div className="demo-note"><span className="info-dot">i</span><span>Example content is shown for UI demonstration. Real OCR and LayoutLMv3 results will replace it after backend integration.</span></div>}
        <div className="analysis-grid">
          <div className="analysis-main">
            <section className="content-card">
              <div className="card-heading"><div><h2><ScanText size={18} /> Extracted text</h2><p>OCR text output, organized by document page</p></div><button className="button button-outline button-small" onClick={copyText}><Copy size={14} /> Copy text</button></div>
              <pre className="extracted-text">{text.replaceAll("\\n", "\n")}</pre>
            </section>
            <section className="content-card model-card">
              <div className="card-heading"><div><h2><BrainCircuit size={18} /> LayoutLMv3 processing</h2><p>Multimodal document understanding</p></div><span className="model-tag">CORE MODEL</span></div>
              <div className="model-inputs"><div><span className="input-symbol text-symbol">T</span><strong>Text tokens</strong><small>OCR words</small></div><div><span className="input-symbol image-symbol"><ImageIcon size={18} /></span><strong>Image patches</strong><small>Page visual input</small></div><div><span className="input-symbol layout-symbol">▦</span><strong>Layout features</strong><small>Bounding boxes</small></div></div>
              <div className="model-output"><Sparkles size={17} /><div><strong>Model output area</strong><small>Encoder representations and task-specific predictions will be displayed here when inference is connected.</small></div></div>
            </section>
          </div>
          <aside className="analysis-aside">
            <section className="content-card"><h3 className="panel-title">Document information</h3>{fields.map(([label, value]) => <div className="detail-row" key={label}><span>{label}</span><strong>{value}</strong></div>)}</section>
            <section className="content-card"><h3 className="panel-title">Next actions</h3><Link className="action-row" to="/summary"><Sparkles size={17} /><span>View AI summary</span></Link><Link className="action-row" to="/questions"><BrainCircuit size={17} /><span>Ask a question</span></Link><Link className="action-row" to="/library"><ArrowDownToLine size={17} /><span>Open document library</span></Link></section>
          </aside>
        </div>
      </>}
    </>
  );
}
