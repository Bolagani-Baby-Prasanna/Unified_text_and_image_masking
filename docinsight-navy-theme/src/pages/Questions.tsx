import { useState } from "react";
import { Bot, MessageCircleQuestion, Send } from "lucide-react";
import PageHeader from "../components/PageHeader";
import { useDocuments } from "../context/DocumentContext";

const suggestions = ["What is the total amount?", "Who is the customer?", "What is the invoice date?", "What are the payment terms?"];

export default function Questions() {
  const { selectedDocument: doc } = useDocuments();
  const [question, setQuestion] = useState("");

  return <>
    <PageHeader eyebrow="DOCUMENT ASSISTANT" title="Ask questions" description="Ask questions about a document and review answers with their supporting context." />
    <div className="qa-layout">
      <section className="content-card chat-card">
        <div className="chat-top"><div className="chat-bot-icon"><Bot size={20} /></div><div><strong>Document assistant</strong><small>{doc ? `Selected: ${doc.name}` : "No document selected"}</small></div><span className="offline-indicator">NOT CONNECTED</span></div>
        <div className="chat-body">
          <div className="chat-empty"><div className="chat-empty-icon"><MessageCircleQuestion size={27} /></div><h2>Document Q&amp;A is not connected yet</h2><p>The AI integration will enable document-grounded answers here. No responses are generated until then.</p><div className="suggestion-grid">{suggestions.map((item) => <button key={item} onClick={() => setQuestion(item)}>{item}</button>)}</div></div>
        </div>
        <form className="chat-input" onSubmit={(event) => event.preventDefault()}><input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Question answering is not connected yet" /><button className="send-button" type="submit" disabled aria-label="Question answering is not connected"><Send size={17} /></button></form>
        <div className="chat-disclaimer">Question answering is unavailable until the document Q&amp;A service is integrated.</div>
      </section>
      <aside className="content-card qa-context"><h3 className="panel-title">Current context</h3><div className="context-file"><div className="file-icon"><MessageCircleQuestion size={17} /></div><div><strong>{doc?.name ?? "No document selected"}</strong><small>{doc?.type ?? "Upload a document"} · {doc?.pages ?? 0} page(s)</small></div></div><div className="context-divider" /><div className="context-step"><span>1</span><p><strong>Retrieve relevant content</strong><small>Find passages related to the user's question.</small></p></div><div className="context-step"><span>2</span><p><strong>Generate grounded answer</strong><small>Answer using the document context.</small></p></div><div className="context-step"><span>3</span><p><strong>Show evidence</strong><small>Display supporting text with the answer.</small></p></div></aside>
    </div>
  </>;
}
