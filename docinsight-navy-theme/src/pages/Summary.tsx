import { BookOpenText, Check, Copy, Lightbulb, ListChecks, Sparkles } from "lucide-react";
import PageHeader from "../components/PageHeader";
import { useDocuments } from "../context/DocumentContext";

const sampleSummary = "This sample invoice is addressed to John Smith and records consulting services. The invoice date is 12 December 2026 and the total payable amount is ₹15,400, including ₹1,400 tax. Payment is due within 15 days.";

export default function Summary() {
  const { documents, selectedDocument } = useDocuments();
  const doc = selectedDocument ?? documents.find((item) => item.status === "Completed");
  const summary = doc?.summary ?? sampleSummary;
  const isSample = !doc?.summary;
  return <>
    <PageHeader eyebrow="DOCUMENT INSIGHTS" title="AI summary" description="A concise overview of the selected document and its key information." />
    {!doc && <div className="demo-note"><span className="info-dot">i</span><span>Showing an illustrative summary. Upload and select a document to associate results with it.</span></div>}
    {isSample && <div className="demo-note"><span className="info-dot">i</span><span>This is sample summary content. A summarization service will generate real results after integration.</span></div>}
    <div className="summary-layout">
      <section className="content-card summary-primary"><div className="summary-heading"><div className="summary-icon"><Sparkles size={21} /></div><div><span className="eyebrow">GENERATED OVERVIEW</span><h2>{doc?.name ?? "Example document"}</h2></div></div><p className="summary-text">{summary}</p><div className="summary-footer"><span><BookOpenText size={15} /> Based on document content</span><button className="button button-outline button-small" onClick={() => navigator.clipboard?.writeText(summary)}><Copy size={14} /> Copy summary</button></div></section>
      <section className="content-card"><div className="card-heading"><div><h2><ListChecks size={18} /> Key points</h2><p>Important details highlighted</p></div></div><ul className="key-points"><li><Check size={16} /> Document type: {doc?.type ?? "Sample"}</li><li><Check size={16} /> Source document: {doc?.name ?? "Example document"}</li><li><Check size={16} /> Summary is associated with the selected document.</li></ul></section>
      <section className="insight-tip"><Lightbulb size={19} /><div><strong>Keep in mind</strong><p>Summaries should be checked against the original document. The connected summarization service should avoid introducing information that is not present in the source.</p></div></section>
    </div>
  </>;
}
