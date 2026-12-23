/** Streaming RAG chat console with inline citation chips and grounding scores. */

import React, { useState } from "react";
import type { ChatMessage, Citation } from "../types";

export interface RagChatProps {
  messages: ChatMessage[];
  streaming: boolean;
  error: string | null;
  scopedDocumentIds: string[];
  onSend: (question: string, documentIds: string[]) => Promise<void>;
  onStop: () => void;
  onClear: () => void;
  onOpenCitation: (citation: Citation) => void;
}

export const RagChat: React.FC<RagChatProps> = ({
  messages,
  streaming,
  error,
  scopedDocumentIds,
  onSend,
  onStop,
  onClear,
  onOpenCitation,
}) => {
  const [draft, setDraft] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed || streaming) return;
    setDraft("");
    await onSend(trimmed, scopedDocumentIds);
  };

  return (
    <section aria-label="RAG chat console" className="edi-chat">
      <header className="edi-panel-header">
        <div>
          <h2>Grounded RAG Assistant</h2>
          <p className="edi-muted">
            {scopedDocumentIds.length > 0
              ? `Scoped to ${scopedDocumentIds.length} selected document(s).`
              : "Querying all indexed documents permitted for your tenant."}
          </p>
        </div>
        <div className="edi-toolbar-controls">
          {streaming && (
            <button type="button" onClick={onStop}>
              Stop generating
            </button>
          )}
          <button type="button" onClick={onClear} disabled={messages.length === 0}>
            Clear chat
          </button>
        </div>
      </header>

      <div className="edi-chat-transcript" role="log" aria-live="polite">
        {messages.length === 0 && (
          <p className="edi-empty">
            Ask a question about your documents. Every answer includes verifiable source citations.
          </p>
        )}

        {messages.map((msg) => (
          <article key={msg.id} className={`edi-chat-msg role-${msg.role}`}>
            <header>
              <strong>{msg.role === "user" ? "You" : "EDI Assistant"}</strong>
              {msg.faithfulnessScore !== undefined && (
                <span className="edi-badge">
                  Faithfulness {(msg.faithfulnessScore * 100).toFixed(0)}%
                </span>
              )}
              {msg.streaming && <span className="edi-muted">streaming...</span>}
            </header>

            <p className="edi-chat-content">{msg.content || (msg.streaming ? "…" : "")}</p>

            {msg.error && (
              <p role="alert" className="edi-error-text">
                {msg.error}
              </p>
            )}

            {msg.citations.length > 0 && (
              <div className="edi-chat-citations" aria-label="Citations">
                {msg.citations.map((citation) => (
                  <button
                    key={`${msg.id}-${citation.chunkId}`}
                    type="button"
                    className="edi-citation-chip"
                    onClick={() => onOpenCitation(citation)}
                  >
                    {citation.documentTitle} · p.{citation.page}
                  </button>
                ))}
              </div>
            )}
          </article>
        ))}
      </div>

      {error && (
        <p role="alert" className="edi-error-text">
          {error}
        </p>
      )}

      <form className="edi-chat-composer" onSubmit={(e) => void handleSubmit(e)}>
        <input
          type="text"
          aria-label="Ask a question"
          placeholder="Ask about retention policies, payment terms, or security controls..."
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          disabled={streaming}
        />
        <button type="submit" disabled={streaming || !draft.trim()}>
          Send
        </button>
      </form>
    </section>
  );
};
