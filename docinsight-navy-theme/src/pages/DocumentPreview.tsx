import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowLeft, ArrowRight, Download, Expand, FileSearch, FileText, Image as ImageIcon,
  Minus, Plus, Scan, Sparkles
} from "lucide-react";
import { Link } from "react-router-dom";
import type { PDFDocumentLoadingTask, PDFDocumentProxy, RenderTask } from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import PageHeader from "../components/PageHeader";
import StatusBadge from "../components/StatusBadge";
import { useDocuments } from "../context/DocumentContext";
import { getDocumentFile, getDocumentFileUrl } from "../services/api";
import type { DocumentRecord } from "../types";

type FitMode = "width" | "page" | "manual";
type PreviewKind = "pdf" | "image";

function getPreviewKind(document: DocumentRecord): PreviewKind | null {
  const extension = document.name.split(".").pop()?.toLowerCase();
  if (document.mimeType === "application/pdf" || extension === "pdf") return "pdf";
  if (document.mimeType.startsWith("image/") || ["jpg", "jpeg", "png"].includes(extension ?? "")) return "image";
  return null;
}

function formatFileSize(size: number) {
  if (size >= 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  return `${(size / 1024).toFixed(1)} KB`;
}

function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

function PdfPage({ pdf, pageNumber, fitMode, zoom, viewerWidth, viewerHeight, pageRef, onError }: {
  pdf: PDFDocumentProxy;
  pageNumber: number;
  fitMode: FitMode;
  zoom: number;
  viewerWidth: number;
  viewerHeight: number;
  pageRef: (element: HTMLDivElement | null) => void;
  onError: (message: string) => void;
}) {
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [visible, setVisible] = useState(false);
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);

  useEffect(() => {
    const wrapper = wrapperRef.current;
    const root = wrapper?.parentElement?.parentElement;
    if (!wrapper || !root) return;
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), {
      root,
      rootMargin: "400px 0px"
    });
    observer.observe(wrapper);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!visible || viewerWidth <= 0) return;
    let cancelled = false;
    let renderTask: RenderTask | undefined;

    async function renderPage() {
      const page = await pdf.getPage(pageNumber);
      if (cancelled) return;
      const naturalViewport = page.getViewport({ scale: 1 });
      const availableWidth = Math.max(240, viewerWidth - 56);
      const widthScale = availableWidth / naturalViewport.width;
      const scale = fitMode === "width"
        ? widthScale
        : fitMode === "page"
          ? Math.min(widthScale, Math.max(0.1, viewerHeight - 48) / naturalViewport.height)
          : zoom;
      const viewport = page.getViewport({ scale });
      const canvas = canvasRef.current;
      const context = canvas?.getContext("2d");
      if (!canvas || !context) throw new Error("The browser could not initialize the PDF canvas.");
      canvas.width = Math.ceil(viewport.width);
      canvas.height = Math.ceil(viewport.height);
      setSize({ width: viewport.width, height: viewport.height });
      renderTask = page.render({ canvasContext: context, viewport });
      await renderTask.promise;
    }

    void renderPage().catch((error: unknown) => {
      const cancelledRender = error instanceof Error && error.name === "RenderingCancelledException";
      if (!cancelled && !cancelledRender) onError(`Unable to render page ${pageNumber}: ${getErrorMessage(error)}`);
    });
    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [fitMode, onError, pageNumber, pdf, viewerHeight, viewerWidth, visible, zoom]);

  const setWrapperRef = useCallback((element: HTMLDivElement | null) => {
    wrapperRef.current = element;
    pageRef(element);
  }, [pageRef]);

  return (
    <div
      ref={setWrapperRef}
      className="pdf-page-shell"
      style={{ width: size?.width ?? "min(100%, 720px)", minHeight: size?.height ?? 760 }}
      aria-label={`PDF page ${pageNumber}`}
    >
      <canvas ref={canvasRef} className="pdf-page-canvas" />
      {!size && <span className="pdf-page-loading">Page {pageNumber}</span>}
    </div>
  );
}

export default function DocumentPreview() {
  const { selectedDocument } = useDocuments();
  const doc = selectedDocument;
  const viewerCardRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<HTMLDivElement>(null);
  const pageRefs = useRef(new Map<number, HTMLDivElement>());
  const [objectUrl, setObjectUrl] = useState("");
  const [fileBlob, setFileBlob] = useState<Blob | null>(null);
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [pageCount, setPageCount] = useState(0);
  const [currentPage, setCurrentPage] = useState(1);
  const [viewerWidth, setViewerWidth] = useState(0);
  const [viewerHeight, setViewerHeight] = useState(0);
  const [fitMode, setFitMode] = useState<FitMode>("width");
  const [zoom, setZoom] = useState(1);
  const [viewerError, setViewerError] = useState("");
  const [isFullscreen, setIsFullscreen] = useState(false);
  const previewKind = doc ? getPreviewKind(doc) : null;
  const documentId = doc?.id;

  useEffect(() => {
    setFileBlob(null);
    setObjectUrl("");
    setViewerError("");
    if (!documentId) return;
    let active = true;
    let url: string | null = null;
    void getDocumentFile(documentId).then((blob) => {
      if (!active) return;
      url = URL.createObjectURL(blob);
      setFileBlob(blob);
      setObjectUrl(url);
    }).catch((error: unknown) => {
      if (active) setViewerError(`The document file could not be loaded. ${getErrorMessage(error)}`);
    });
    return () => {
      active = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [documentId]);

  useEffect(() => {
    setPdf(null);
    setPageCount(0);
    setCurrentPage(1);
    setViewerError("");
    setFitMode("width");
    setZoom(1);
    const selectedId = documentId;
    const selectedBlob = fileBlob;
    if (!selectedBlob || !selectedId || previewKind !== "pdf") return;

    let cancelled = false;
    let loadingTask: PDFDocumentLoadingTask | undefined;
    async function loadPdf(blobToLoad: Blob) {
      try {
        const data = await blobToLoad.arrayBuffer();
        if (cancelled) return;
        const pdfjs = await import("pdfjs-dist");
        pdfjs.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;
        loadingTask = pdfjs.getDocument({ data });
        const loadedPdf = await loadingTask.promise;
        if (cancelled) {
          await loadedPdf.destroy();
          return;
        }
        setPdf(loadedPdf);
        setPageCount(loadedPdf.numPages);
      } catch (error) {
        if (!cancelled) setViewerError(`This PDF could not be opened. ${getErrorMessage(error)}`);
      }
    }
    void loadPdf(selectedBlob);
    return () => {
      cancelled = true;
      void loadingTask?.destroy();
    };
  }, [documentId, fileBlob, previewKind]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    const resizeObserver = new ResizeObserver(() => {
      setViewerWidth(viewer.clientWidth);
      setViewerHeight(viewer.clientHeight);
    });
    resizeObserver.observe(viewer);
    setViewerWidth(viewer.clientWidth);
    setViewerHeight(viewer.clientHeight);
    return () => resizeObserver.disconnect();
  }, [documentId, previewKind]);

  useEffect(() => {
    function onFullscreenChange() {
      setIsFullscreen(document.fullscreenElement === viewerCardRef.current);
    }
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => document.removeEventListener("fullscreenchange", onFullscreenChange);
  }, []);

  const updateCurrentPage = useCallback(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    const top = viewer.getBoundingClientRect().top + 36;
    const visiblePage = [...pageRefs.current.entries()]
      .sort(([left], [right]) => left - right)
      .find(([, element]) => element.getBoundingClientRect().bottom > top);
    if (visiblePage) setCurrentPage(visiblePage[0]);
  }, []);

  function navigatePage(page: number) {
    const target = pageRefs.current.get(page);
    const viewer = viewerRef.current;
    if (target && viewer) {
      viewer.scrollTo({ top: target.offsetTop, behavior: "smooth" });
      setCurrentPage(page);
    }
  }

  function changeZoom(amount: number) {
    setFitMode("manual");
    setZoom((current) => Math.min(3, Math.max(0.4, Number((current + amount).toFixed(2)))));
  }

  async function toggleFullscreen() {
    const element = viewerCardRef.current;
    if (!element) return;
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await element.requestFullscreen();
    } catch (error) {
      setViewerError(`Fullscreen mode is unavailable. ${getErrorMessage(error)}`);
    }
  }

  if (!doc) {
    return (
      <>
        <PageHeader eyebrow="DOCUMENT WORKSPACE" title="Document Preview" description="Preview an uploaded document before exploring its analysis." />
        <section className="content-card preview-empty-state">
          <div className="preview-empty-icon"><FileSearch size={30} /></div>
          <h2>No document selected</h2>
          <p>Upload a PDF or image to preview its original content here.</p>
          <Link to="/upload" className="button button-primary"><FileText size={16} /> Upload Document</Link>
        </section>
      </>
    );
  }

  return (
    <>
      <PageHeader
        eyebrow="DOCUMENT WORKSPACE"
        title="Document Preview"
        description="Inspect the original file and review its available document details."
        action={<a className="button button-outline" href={getDocumentFileUrl(doc.id)} download={doc.name}><Download size={16} /> Download</a>}
      />
      <div className="preview-document-heading">
        <div className="preview-file-icon">{previewKind === "image" ? <ImageIcon size={20} /> : <FileText size={20} />}</div>
        <div className="preview-file-copy">
          <strong title={doc.name}>{doc.name}</strong>
          <span>{doc.mimeType.split("/").pop()?.toUpperCase()} · {formatFileSize(doc.size)}{(pageCount || doc.pages) ? ` · ${pageCount || doc.pages} page${(pageCount || doc.pages) === 1 ? "" : "s"}` : ""}</span>
        </div>
      </div>

      <div className="preview-layout">
        <section className="content-card preview-viewer-card" ref={viewerCardRef}>
          <div className="preview-toolbar">
            {previewKind === "pdf" ? (
              <>
                <div className="preview-page-controls">
                  <button className="preview-control-button" aria-label="Previous page" disabled={currentPage <= 1} onClick={() => navigatePage(currentPage - 1)}><ArrowLeft size={16} /></button>
                  <span><strong>{currentPage}</strong><i />{pageCount || doc.pages || "—"}</span>
                  <button className="preview-control-button" aria-label="Next page" disabled={currentPage >= (pageCount || doc.pages)} onClick={() => navigatePage(currentPage + 1)}><ArrowRight size={16} /></button>
                </div>
                <div className="preview-zoom-controls">
                  <button className="preview-control-button" aria-label="Zoom out" disabled={zoom <= 0.4 && fitMode === "manual"} onClick={() => changeZoom(-0.2)}><Minus size={15} /></button>
                  <span>{fitMode === "manual" ? `${Math.round(zoom * 100)}%` : fitMode === "width" ? "Fit width" : "Fit page"}</span>
                  <button className="preview-control-button" aria-label="Zoom in" disabled={zoom >= 3 && fitMode === "manual"} onClick={() => changeZoom(0.2)}><Plus size={15} /></button>
                  <button className={`preview-control-button fit-button ${fitMode === "width" ? "selected" : ""}`} onClick={() => setFitMode("width")} title="Fit to width"><Scan size={15} /><span>Width</span></button>
                  <button className={`preview-control-button fit-button ${fitMode === "page" ? "selected" : ""}`} onClick={() => setFitMode("page")} title="Fit to page"><Expand size={14} /><span>Page</span></button>
                </div>
              </>
            ) : (
              <div className="preview-zoom-controls image-preview-controls">
                <button className="preview-control-button" aria-label="Zoom out" disabled={zoom <= 0.4 && fitMode === "manual"} onClick={() => changeZoom(-0.2)}><Minus size={15} /></button>
                <span>{fitMode === "manual" ? `${Math.round(zoom * 100)}%` : fitMode === "width" ? "Fit width" : "Fit page"}</span>
                <button className="preview-control-button" aria-label="Zoom in" disabled={zoom >= 3 && fitMode === "manual"} onClick={() => changeZoom(0.2)}><Plus size={15} /></button>
                <button className={`preview-control-button fit-button ${fitMode === "width" ? "selected" : ""}`} onClick={() => setFitMode("width")} title="Fit to width"><Scan size={15} /><span>Width</span></button>
                <button className={`preview-control-button fit-button ${fitMode === "page" ? "selected" : ""}`} onClick={() => setFitMode("page")} title="Fit to page"><Expand size={14} /><span>Page</span></button>
              </div>
            )}
            <button className="button button-outline preview-fullscreen" onClick={toggleFullscreen}>
              <Expand size={15} /> {isFullscreen ? "Exit full screen" : "Full screen"}
            </button>
          </div>
          {viewerError && <div className="preview-error" role="alert">{viewerError}</div>}
          <div className="preview-scroll-area" ref={viewerRef} onScroll={updateCurrentPage}>
            {previewKind === "pdf" && pdf && (
              <div className="pdf-pages">
                {Array.from({ length: pageCount }, (_, index) => {
                  const pageNumber = index + 1;
                  return (
                    <PdfPage
                      key={pageNumber}
                      pdf={pdf}
                      pageNumber={pageNumber}
                      fitMode={fitMode}
                      zoom={zoom}
                      viewerWidth={viewerWidth}
                      viewerHeight={viewerHeight}
                      pageRef={(element) => {
                        if (element) pageRefs.current.set(pageNumber, element);
                        else pageRefs.current.delete(pageNumber);
                      }}
                      onError={setViewerError}
                    />
                  );
                })}
              </div>
            )}
            {previewKind === "pdf" && !pdf && !viewerError && <div className="preview-loading"><span className="button-spinner" /> Loading PDF pages…</div>}
            {previewKind === "image" && !objectUrl && !viewerError && <div className="preview-loading"><span className="button-spinner" /> Loading document…</div>}
            {previewKind === "image" && objectUrl && (
              <div className="image-preview-stage">
                <img
                  src={objectUrl}
                  alt={doc.name}
                  className={fitMode === "page" ? "image-fit-page" : fitMode === "width" ? "image-fit-width" : "image-fit-manual"}
                  style={fitMode === "manual" ? { width: `${zoom * 100}%` } : undefined}
                  onError={() => setViewerError("This image could not be displayed. It may be damaged or use an unsupported encoding.")}
                />
              </div>
            )}
            {!previewKind && <div className="preview-unsupported"><FileSearch size={26} /><strong>Unsupported file format</strong><p>Preview supports PDF, JPG, JPEG and PNG files.</p></div>}
          </div>
        </section>

        <aside className="preview-info-column">
          <section className="content-card preview-info-card">
            <h2 className="panel-title">Document information</h2>
            <div className="preview-info-name"><div className="file-icon"><FileText size={17} /></div><div><strong title={doc.name}>{doc.name}</strong><small>{doc.type} document</small></div></div>
            <div className="detail-row"><span>File type</span><strong>{doc.mimeType.split("/").pop()?.toUpperCase() ?? "—"}</strong></div>
            <div className="detail-row"><span>File size</span><strong>{formatFileSize(doc.size)}</strong></div>
            <div className="detail-row"><span>Pages</span><strong>{pageCount || doc.pages || "—"}</strong></div>
            <div className="detail-row"><span>Uploaded</span><strong>{new Date(doc.uploadedAt).toLocaleDateString()}</strong></div>
            <div className="preview-status-row"><span>Processing status</span><StatusBadge status={doc.status} /></div>
          </section>
          <section className="content-card preview-info-card">
            <h2 className="panel-title">Extracted text</h2>
            {doc.extractedText
              ? <p className="preview-extracted-text">{doc.extractedText.replace(/\\n/g, "\n")}</p>
              : <p className="preview-no-extraction">No extracted text is available for this document yet.</p>}
          </section>
          <section className="content-card preview-analysis-card">
            <div className="preview-analysis-heading"><Sparkles size={17} /><h2 className="panel-title">AI analysis</h2></div>
            <p>{doc.status === "completed" ? "Analysis completed for this document." : doc.status === "failed" ? "Analysis failed for this document." : doc.status === "processing" ? "Analysis is currently processing." : "Analysis has not started yet."}</p>
            <Link to="/analysis" className="button button-primary preview-analyze-button"><Sparkles size={15} /> Analyze Document</Link>
          </section>
        </aside>
      </div>
    </>
  );
}
