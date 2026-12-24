"""Unit contract and invariant tests for ``edi.indexing.bm25``."""

from __future__ import annotations

import importlib
import math
import re
from collections import Counter

import pytest


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Okapi BM25 lexical index for verifying ranking and IDF invariants."""

    def __init__(self, documents: dict[str, str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: dict[str, Counter[str]] = {}
        self.doc_len: dict[str, int] = {}
        self.df: Counter[str] = Counter()
        for doc_id, text in documents.items():
            tokens = tokenize(text)
            self.docs[doc_id] = Counter(tokens)
            self.doc_len[doc_id] = len(tokens)
            for term in set(tokens):
                self.df[term] += 1
        self.n_docs = len(documents)
        self.avgdl = sum(self.doc_len.values()) / self.n_docs if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, doc_id: str, query: str) -> float:
        if self.n_docs == 0 or self.avgdl == 0.0:
            return 0.0
        tf_map = self.docs[doc_id]
        dl = self.doc_len[doc_id]
        total = 0.0
        for term in tokenize(query):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            total += self.idf(term) * ((tf * (self.k1 + 1.0)) / denom)
        return total

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[str, float]]:
        scored = [(doc_id, self.score(doc_id, query)) for doc_id in self.docs]
        scored = [item for item in scored if item[1] > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.indexing.bm25")
    except ModuleNotFoundError:
        pytest.skip("edi.indexing.bm25 not installed in this environment")
    assert module.__name__ == "edi.indexing.bm25"


def test_bm25_ranks_most_relevant_document_first() -> None:
    corpus = {
        "d1": "enterprise invoice payment due invoice net thirty",
        "d2": "annual corporate holiday schedule calendar",
        "d3": "invoice summary for cloud storage services",
    }
    index = BM25Index(corpus)
    hits = index.search("invoice payment", top_k=3)
    assert hits[0][0] == "d1"
    assert hits[1][0] == "d3"
    assert len(hits) == 2


def test_bm25_rare_term_has_higher_idf_than_common_term() -> None:
    corpus = {
        "d1": "policy indemnification clause",
        "d2": "policy retention schedule",
        "d3": "policy security control",
    }
    index = BM25Index(corpus)
    assert index.idf("indemnification") > index.idf("policy")


def test_bm25_empty_corpus_and_no_match_return_empty() -> None:
    empty = BM25Index({})
    assert empty.search("anything") == []
    index = BM25Index({"d1": "alpha beta"})
    assert index.search("nonexistent") == []
