import { useState, type FormEvent } from "react";
import { Bot, MessageCircleQuestion, Send } from "lucide-react";
import PageHeader from "../components/PageHeader";
import { useDocuments } from "../context/DocumentContext";
import { askDocumentQuestion } from "../services/api";
import type { ChatMessage } from "../types";

const suggestions = ["What is the total amount?", "Who is the customer?", "What is the invoice date?", "What are the payment terms?"];

export default function Questions() {
  const { selectedDocument: doc } = useDocuments();
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submitQuestion = async (event: FormEvent) => {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!doc || !trimmedQuestion || loading) return;

    setLoading(true);
    setError(null);
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: trimmedQuestion,
        createdAt: new Date().toISOString()
      }
    ]);
    setQuestion("");

    try {
      const response = await askDocumentQuestion(doc.id, trimmedQuestion);
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          createdAt: new Date().toISOString(),
          source: response.sourceText
        }
      ]);
    } catch (submissionError) {
      setError(submissionError instanceof Error ? submissionError.message : "Could not answer the question.");
    } finally {
      setLoading(false);
    }
  };

  return <>
    <PageHeader eyebrow="DOCUMENT ASSISTANT" title="Ask questions" description="Ask questions about a document and review answers with their supporting context." />
    <div className="qa-layout">
      <section className="content-card chat-card">
        <div className="chat-top"><div className="chat-bot-icon"><Bot size={20} /></div><div><strong>Document assistant</strong><small>{doc ? `Selected: ${doc.name}` : "No document selected"}</small></div><span className={doc ? "online-indicator" : "offline-indicator"}>{doc ? "READY" : "NOT CONNECTED"}</span></div>
        <div className="chat-body">
          {messages.length === 0 ? (
            <div className="chat-empty"><div className="chat-empty-icon"><MessageCircleQuestion size={27} /></div><h2>Ask about this document</h2><p>Answers are grounded in document text and include supporting page context.</p><div className="suggestion-grid">{suggestions.map((item) => <button key={item} onClick={() => setQuestion(item)}>{item}</button>)}</div></div>
          ) : (
            <div className="chat-messages">
              {messages.map((message) => (
                <div className={`message ${message.role}`} key={message.id}>
                  <div className="message-content">
                    <p>{message.content}</p>
                    {message.source ? <small>Source passages: {message.source}</small> : null}
                  </div>
                </div>
              ))}
              {loading ? <div className="message assistant"><div className="message-content"><p>Searching the document...</p></div></div> : null}
            </div>
          )}
          {error ? <p className="chat-error">{error}</p> : null}
        </div>
        <form className="chat-input" onSubmit={submitQuestion}><input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder={doc ? "Ask a question about this document" : "Select a document first"} disabled={!doc || loading} /><button className="send-button" type="submit" disabled={!doc || !question.trim() || loading} aria-label="Ask document question"><Send size={17} /></button></form>
        <div className="chat-disclaimer">Answers are generated only from retrieved document text.</div>
      </section>
      <aside className="content-card qa-context"><h3 className="panel-title">Current context</h3><div className="context-file"><div className="file-icon"><MessageCircleQuestion size={17} /></div><div><strong>{doc?.name ?? "No document selected"}</strong><small>{doc?.type ?? "Upload a document"} · {doc?.pages ?? 0} page(s)</small></div></div><div className="context-divider" /><div className="context-step"><span>1</span><p><strong>Retrieve relevant content</strong><small>Find passages related to the user's question.</small></p></div><div className="context-step"><span>2</span><p><strong>Generate grounded answer</strong><small>Answer using the document context.</small></p></div><div className="context-step"><span>3</span><p><strong>Show evidence</strong><small>Display supporting text with the answer.</small></p></div></aside>
    </div>
  </>;
}
