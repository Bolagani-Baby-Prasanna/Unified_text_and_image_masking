import { useRef, useState, type DragEvent, type ChangeEvent } from "react";
import { CheckCircle2, FileText, FolderOpen, Info, UploadCloud, X, Sparkles, ShieldCheck, Eye } from "lucide-react";
import { Link } from "react-router-dom";
import PageHeader from "../components/PageHeader";
import { useDocuments } from "../context/DocumentContext";
import { uploadDocument } from "../services/api";
import type { DocumentKind, DocumentRecord } from "../types";

const kinds: DocumentKind[] = ["Invoice", "Receipt", "Form", "Resume", "Report", "Other"];
const accepted = ".pdf,.png,.jpg,.jpeg";

export default function Upload() {
  const inputRef = useRef<HTMLInputElement>(null);
  const { addDocument } = useDocuments();
  const [file, setFile] = useState<File | null>(null);
  const [uploadedDocument, setUploadedDocument] = useState<DocumentRecord | null>(null);
  const [kind, setKind] = useState<DocumentKind>("Other");
  const [title, setTitle] = useState("");
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);

  function choose(next: File | undefined) {
    if (!next) return;
    const valid = /\.(pdf|png|jpe?g)$/i.test(next.name);
    if (!valid) { setError("Please choose a PDF, PNG or JPG file."); return; }
    if (next.size > 15 * 1024 * 1024) { setError("File size must be 15 MB or less."); return; }
    setError(""); setUploadedDocument(null); setFile(next); setTitle(next.name.replace(/\.[^.]+$/, ""));
  }
  function onDrop(event: DragEvent<HTMLDivElement>) { event.preventDefault(); setDragging(false); choose(event.dataTransfer.files[0]); }
  function onChange(event: ChangeEvent<HTMLInputElement>) { choose(event.target.files?.[0]); }

  async function submitUpload() {
    if (!file) { setError("Choose a document before starting analysis."); return; }
    setUploading(true); setError(""); setUploadProgress(0);
    try {
      const document = await uploadDocument(file, kind, title.trim(), setUploadProgress);
      addDocument(document);
      setUploadedDocument(document);
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "The document upload failed.");
    } finally {
      setUploading(false);
    }
  }

  return (
    <>
      <PageHeader eyebrow="DOCUMENT WORKSPACE" title="Upload a document" description="Choose a file and category to store it in your workspace. AI analysis modules are not connected yet." />
      <div className="upload-layout">
        <section className="content-card upload-main">
          <div className={`dropzone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`} onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop} onClick={() => !uploading && inputRef.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inputRef.current?.click(); } }}>
            <input ref={inputRef} type="file" accept={accepted} hidden onChange={onChange} />
            <div className="upload-cloud"><UploadCloud size={29} /></div>
            <h3>{uploadedDocument ? "Document uploaded successfully" : file ? "Document selected successfully" : "Drag and drop your document here"}</h3>
            <p>{uploadedDocument ? "Your file is stored and ready to preview." : file ? "Your file is ready to upload." : "or click to browse files from your computer"}</p>
            <span className="button button-outline"><FolderOpen size={16} /> {file ? "Choose another file" : "Browse files"}</span>
            <small>Supported formats: PDF, JPG, PNG · Maximum size: 15 MB</small>
          </div>
          {error && <div className="form-error" role="alert">{error}</div>}
          {uploadedDocument && <div className="form-success" role="status"><CheckCircle2 size={17} /> {uploadedDocument.name} uploaded. AI analysis has not started.</div>}
          {file && <div className="selected-file"><div className="file-icon large"><FileText size={20} /></div><div className="selected-file-info"><strong>{file.name}</strong>          <small>{(file.size / 1024).toFixed(1)} KB · Ready to upload</small></div><CheckCircle2 size={19} className="success-icon" /><button className="icon-button" onClick={() => { setFile(null); setTitle(""); if (inputRef.current) inputRef.current.value = ""; }} aria-label="Remove file"><X size={17} /></button></div>}
          <div className="form-grid">
            <label className="field"><span>Document title</span><input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Enter document title" /></label>
            <label className="field"><span>Document category</span><select value={kind} onChange={(e) => setKind(e.target.value as DocumentKind)}>{kinds.map((item) => <option key={item}>{item}</option>)}</select></label>
          </div>
          <div className="upload-actions">
            <button className="button button-primary analyze-button" onClick={submitUpload} disabled={!file || uploading || Boolean(uploadedDocument)}>{uploading ? <><span className="button-spinner" /> Uploading{uploadProgress ? ` ${uploadProgress}%` : "…"} </> : <><UploadCloud size={17} /> Upload document</>}</button>
            {uploadedDocument ? <><Link className="button button-outline" to="/preview"><Eye size={16} /> Preview document</Link><Link className="button button-ghost" to="/analysis"><Sparkles size={16} /> Analyze Document</Link></> : <button className="button button-ghost" onClick={() => { setFile(null); setTitle(""); setError(""); setUploadedDocument(null); if (inputRef.current) inputRef.current.value = ""; }} disabled={uploading}>Clear</button>}
          </div>
          {uploading && <div className="upload-progress-track" role="progressbar" aria-label="Upload progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={uploadProgress}><span style={{ width: `${uploadProgress}%` }} /></div>}
        </section>
        <aside className="upload-aside">
          <div className="content-card side-info"><div className="side-info-icon"><Sparkles size={19} /></div><h3>Your analysis journey</h3><ol className="steps-list"><li><b>01</b><span><strong>Upload and validate</strong><small>Choose a supported file and confirm its document type.</small></span></li><li><b>02</b><span><strong>Extract text and layout</strong><small>OCR identifies text and its position on the page.</small></span></li><li><b>03</b><span><strong>Understand the document</strong><small>LayoutLMv3 combines text, image and layout information.</small></span></li><li><b>04</b><span><strong>Explore insights</strong><small>Review extracted content, summaries and document Q&A.</small></span></li></ol></div>
          <div className="privacy-card"><ShieldCheck size={20} /><div><strong>File requirements</strong><p>PDF, JPG or PNG files up to 15 MB. For best results, use clear, readable scans.</p></div></div>
          <div className="upload-tip"><Info size={16} /><span>Your file and metadata are stored by the backend. OCR, model inference, summarization and Q&amp;A will be added by their respective AI modules.</span></div>
        </aside>
      </div>
    </>
  );
}
