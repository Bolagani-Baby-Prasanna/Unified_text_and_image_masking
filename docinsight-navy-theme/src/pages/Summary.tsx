import { BookOpenText, Check, Copy, Lightbulb, ListChecks, Sparkles } from "lucide-react";
import PageHeader from "../components/PageHeader";
import { useDocuments } from "../context/DocumentContext";

export default function Summary() {
  const { selectedDocument } = useDocuments();
  const doc = selectedDocument;
  const summary = doc?.summary ?? "No AI summary is available yet. Summarization will be added by the AI integration.";
  return <>
    <PageHeader eyebrow="DOCUMENT INSIGHTS" title="AI summary" description="A concise overview of the selected document and its key information." />
    {!doc && <div className="demo-note"><span className="info-dot">i</span><span>Select or upload a document to associate future summary results with it.</span></div>}
    <div className="summary-layout">
      <section className="content-card summary-primary"><div className="summary-heading"><div className="summary-icon"><Sparkles size={21} /></div><div><span className="eyebrow">GENERATED OVERVIEW</span><h2>{doc?.name ?? "No document selected"}</h2></div></div><p className="summary-text">{summary}</p><div className="summary-footer"><span><BookOpenText size={15} /> {doc ? "Summary status: not generated" : "No source document selected"}</span><button className="button button-outline button-small" onClick={() => navigator.clipboard?.writeText(summary)}><Copy size={14} /> Copy summary</button></div></section>
      <section className="content-card"><div className="card-heading"><div><h2><ListChecks size={18} /> Key points</h2><p>Important details highlighted</p></div></div><ul className="key-points"><li><Check size={16} /> Document type: {doc?.type ?? "—"}</li><li><Check size={16} /> Source document: {doc?.name ?? "—"}</li><li><Check size={16} /> Summary generation is not connected.</li></ul></section>
      <section className="insight-tip"><Lightbulb size={19} /><div><strong>Keep in mind</strong><p>Summaries should be checked against the original document. The connected summarization service should avoid introducing information that is not present in the source.</p></div></section>
    </div>
  </>;
}
