import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import React, { useState } from "react";

interface Citation {
  docId: string;
  title: string;
  page: number;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
}

function RagChatFixture({
  onAsk,
}: {
  onAsk: (question: string) => Promise<{ answer: string; citations: Citation[] }>;
}) {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const q = input.trim();
    if (!q || loading) return;
    setError(null);
    setMessages((prev) => [...prev, { id: `u-${prev.length}`, role: "user", content: q }]);
    setInput("");
    setLoading(true);
    try {
      const response = await onAsk(q);
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${prev.length}`,
          role: "assistant",
          content: response.answer,
          citations: response.citations,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section aria-label="RAG assistant">
      <div role="log">
        {messages.map((msg) => (
          <div key={msg.id} data-role={msg.role}>
            <p>{msg.content}</p>
            {msg.citations?.map((c) => (
              <span key={`${c.docId}-${c.page}`} data-testid="citation">
                {c.title} (p.{c.page})
              </span>
            ))}
          </div>
        ))}
      </div>
      {loading && <p role="status">Thinking...</p>}
      {error && <p role="alert">{error}</p>}
      <form onSubmit={handleSubmit}>
        <input
          aria-label="Ask a question"
          value={input}
          onChange={(e) => setInput(e.target.value)}
        />
        <button type="submit" disabled={!input.trim() || loading}>
          Send
        </button>
      </form>
    </section>
  );
}

describe("RagChat contract", () => {
  it("submits question, renders assistant answer, and displays citations", async () => {
    const onAsk = vi.fn().mockResolvedValue({
      answer: "Payment terms are Net 30.",
      citations: [{ docId: "msa-1", title: "MSA.pdf", page: 4 }],
    });

    render(<RagChatFixture onAsk={onAsk} />);
    const send = screen.getByRole("button", { name: "Send" });
    expect(send).toBeDisabled();

    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "What are the payment terms?" },
    });
    expect(send).not.toBeDisabled();
    fireEvent.click(send);

    await waitFor(() => {
      expect(screen.getByText("Payment terms are Net 30.")).toBeInTheDocument();
    });
    expect(onAsk).toHaveBeenCalledWith("What are the payment terms?");
    expect(screen.getByTestId("citation")).toHaveTextContent("MSA.pdf (p.4)");
  });

  it("displays an alert when the RAG query rejects", async () => {
    const onAsk = vi.fn().mockRejectedValue(new Error("Index unavailable"));
    render(<RagChatFixture onAsk={onAsk} />);
    fireEvent.change(screen.getByLabelText("Ask a question"), {
      target: { value: "Summarize risk" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Index unavailable");
    });
  });
});
