/** React hooks for hybrid search and streaming RAG chat state. */

import { useCallback, useRef, useState } from "react";
import { defaultApiClient, type EdiApiClient } from "../api";
import type {
  ChatMessage,
  SearchFilters,
  SearchHit,
  SearchResponse,
} from "../types";

export function useSearch(client: EdiApiClient = defaultApiClient) {
  const [query, setQuery] = useState("");
  const [alpha, setAlpha] = useState(0.5);
  const [topK, setTopK] = useState(10);
  const [filters, setFilters] = useState<SearchFilters>({});
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const execute = useCallback(
    async (overrideQuery?: string, overrideFilters?: SearchFilters) => {
      const activeQuery = (overrideQuery ?? query).trim();
      if (!activeQuery) {
        setResponse(null);
        return;
      }
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setLoading(true);
      setError(null);
      try {
        const result = await client.search(
          {
            query: activeQuery,
            alpha,
            topK,
            filters: overrideFilters ?? filters,
          },
          controller.signal,
        );
        setResponse(result);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setError(err instanceof Error ? err.message : "Search failed");
      } finally {
        setLoading(false);
      }
    },
    [alpha, client, filters, query, topK],
  );

  const updateFilter = useCallback(
    <K extends keyof SearchFilters>(key: K, value: SearchFilters[K]) => {
      setFilters((prev) => ({ ...prev, [key]: value }));
    },
    [],
  );

  const resetFilters = useCallback(() => {
    setFilters({});
  }, []);

  const hits: SearchHit[] = response?.hits ?? [];

  return {
    query,
    alpha,
    topK,
    filters,
    response,
    hits,
    loading,
    error,
    setQuery,
    setAlpha,
    setTopK,
    setFilters,
    updateFilter,
    resetFilters,
    execute,
  };
}

export function useRagChat(client: EdiApiClient = defaultApiClient) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const sendMessage = useCallback(
    async (question: string, documentIds: string[] = []) => {
      const trimmed = question.trim();
      if (!trimmed || streaming) {
        return;
      }

      const now = new Date().toISOString();
      const userId = `u-${Date.now()}`;
      const assistantId = `a-${Date.now() + 1}`;

      setError(null);
      setStreaming(true);
      setMessages((prev) => [
        ...prev,
        { id: userId, role: "user", content: trimmed, citations: [], createdAt: now },
        {
          id: assistantId,
          role: "assistant",
          content: "",
          citations: [],
          streaming: true,
          createdAt: now,
        },
      ]);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await client.streamRagAnswer(
          trimmed,
          documentIds,
          (event) => {
            setMessages((prev) =>
              prev.map((msg) => {
                if (msg.id !== assistantId) {
                  return msg;
                }
                switch (event.type) {
                  case "token":
                    return { ...msg, content: msg.content + (event.token ?? "") };
                  case "citation":
                    return event.citation
                      ? { ...msg, citations: [...msg.citations, event.citation] }
                      : msg;
                  case "metadata":
                    return { ...msg, faithfulnessScore: event.faithfulnessScore };
                  case "error":
                    return { ...msg, error: event.message ?? "Stream error", streaming: false };
                  case "done":
                    return { ...msg, streaming: false };
                  default:
                    return msg;
                }
              }),
            );
          },
          controller.signal,
        );
      } catch (err) {
        if (!(err instanceof DOMException && err.name === "AbortError")) {
          const msgText = err instanceof Error ? err.message : "Failed to stream answer";
          setError(msgText);
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId ? { ...msg, error: msgText, streaming: false } : msg,
            ),
          );
        }
      } finally {
        setMessages((prev) =>
          prev.map((msg) => (msg.id === assistantId ? { ...msg, streaming: false } : msg)),
        );
        setStreaming(false);
        abortRef.current = null;
      }
    },
    [client, streaming],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
    setStreaming(false);
  }, []);

  const clear = useCallback(() => {
    abortRef.current?.abort();
    setStreaming(false);
    setMessages([]);
    setError(null);
  }, []);

  return { messages, streaming, error, sendMessage, stop, clear };
}
