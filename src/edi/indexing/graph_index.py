"""In-memory document knowledge graph with k-hop traversal and entity-hop retrieval."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from edi.indexing.base import SearchHit


@dataclass(frozen=True, slots=True)
class GraphNode:
    """Vertex representing a document, entity, concept, or section."""

    node_id: str
    node_type: str
    label: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Directed weighted edge linking two knowledge-graph nodes."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    attributes: dict[str, Any] = field(default_factory=dict)


class DocumentKnowledgeGraph:
    """Thread-safe undirected/directed traversal graph over documents and entities."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._nodes: dict[str, GraphNode] = {}
        self._adj: dict[str, list[GraphEdge]] = defaultdict(list)
        self._rev_adj: dict[str, list[GraphEdge]] = defaultdict(list)

    def add_node(self, node: GraphNode) -> None:
        with self._lock:
            self._nodes[node.node_id] = node

    def get_node(self, node_id: str) -> GraphNode | None:
        with self._lock:
            return self._nodes.get(node_id)

    def add_edge(self, edge: GraphEdge) -> None:
        with self._lock:
            if edge.source not in self._nodes:
                self._nodes[edge.source] = GraphNode(edge.source, "unknown", edge.source)
            if edge.target not in self._nodes:
                self._nodes[edge.target] = GraphNode(edge.target, "unknown", edge.target)
            self._adj[edge.source].append(edge)
            self._rev_adj[edge.target].append(edge)

    def index_document_entities(
        self,
        doc_id: str,
        entities: Iterable[tuple[str, str]],
        *,
        doc_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Link a document node to extracted ``(entity_id, label)`` pairs."""
        doc_node_id = f"doc:{doc_id}"
        self.add_node(
            GraphNode(
                node_id=doc_node_id,
                node_type="document",
                label=doc_id,
                attributes=dict(doc_metadata or {}),
            )
        )
        for entity_id, label in entities:
            ent_node_id = f"ent:{entity_id}"
            self.add_node(GraphNode(node_id=ent_node_id, node_type=label, label=entity_id))
            self.add_edge(GraphEdge(source=doc_node_id, target=ent_node_id, relation="MENTIONS"))

    def neighbors(self, node_id: str, *, undirected: bool = True) -> list[tuple[str, float, str]]:
        """Return adjacent ``(neighbor_id, weight, relation)`` tuples."""
        with self._lock:
            result = [(e.target, e.weight, e.relation) for e in self._adj.get(node_id, ())]
            if undirected:
                result.extend((e.source, e.weight, e.relation) for e in self._rev_adj.get(node_id, ()))
            return result

    def k_hop_bfs(
        self,
        seed_ids: Sequence[str],
        *,
        max_hops: int = 2,
        undirected: bool = True,
    ) -> dict[str, int]:
        """Return minimum hop distances from ``seed_ids`` within ``max_hops``."""
        if max_hops < 0:
            raise ValueError("max_hops must be non-negative")
        with self._lock:
            distances: dict[str, int] = {}
            queue: deque[tuple[str, int]] = deque()
            for seed in seed_ids:
                if seed in self._nodes and seed not in distances:
                    distances[seed] = 0
                    queue.append((seed, 0))
            while queue:
                current, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                for neighbor_id, _, _ in self.neighbors(current, undirected=undirected):
                    if neighbor_id not in distances:
                        distances[neighbor_id] = depth + 1
                        queue.append((neighbor_id, depth + 1))
            return distances

    def shortest_path(
        self,
        source: str,
        target: str,
        *,
        max_hops: int = 6,
    ) -> list[str] | None:
        """Return the shortest node-ID path between ``source`` and ``target``."""
        with self._lock:
            if source not in self._nodes or target not in self._nodes:
                return None
            if source == target:
                return [source]
            visited = {source}
            queue: deque[tuple[str, list[str]]] = deque([(source, [source])])
            while queue:
                current, path = queue.popleft()
                if len(path) - 1 >= max_hops:
                    continue
                for neighbor_id, _, _ in self.neighbors(current, undirected=True):
                    if neighbor_id == target:
                        return [*path, target]
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        queue.append((neighbor_id, [*path, neighbor_id]))
            return None

    def pagerank(self, *, damping: float = 0.85, iterations: int = 25) -> dict[str, float]:
        """Compute undirected PageRank centrality across all graph nodes."""
        with self._lock:
            nodes = list(self._nodes.keys())
            n = len(nodes)
            if n == 0:
                return {}
            scores = {nid: 1.0 / n for nid in nodes}
            adj_map = {nid: [nbr for nbr, _, _ in self.neighbors(nid, undirected=True)] for nid in nodes}
            base = (1.0 - damping) / n
            for _ in range(iterations):
                updated = {nid: base for nid in nodes}
                for nid, nbrs in adj_map.items():
                    if not nbrs:
                        continue
                    share = (damping * scores[nid]) / len(nbrs)
                    for nbr in nbrs:
                        updated[nbr] += share
                scores = updated
            return {nid: round(score, 6) for nid, score in scores.items()}

    def node_count(self) -> int:
        with self._lock:
            return len(self._nodes)

    def edge_count(self) -> int:
        with self._lock:
            return sum(len(edges) for edges in self._adj.values())


class EntityHopRetriever:
    """Retrieves documents connected to seed entities via decaying hop scores."""

    def __init__(self, graph: DocumentKnowledgeGraph, *, hop_decay: float = 0.55) -> None:
        if not (0.0 < hop_decay <= 1.0):
            raise ValueError("hop_decay must be in (0, 1]")
        self._graph = graph
        self._hop_decay = hop_decay

    def retrieve_by_entities(
        self,
        entity_ids: Sequence[str],
        *,
        max_hops: int = 2,
        top_k: int = 10,
        exclude_doc_ids: set[str] | None = None,
    ) -> list[SearchHit]:
        excluded = exclude_doc_ids or set()
        seeds = [eid if eid.startswith("ent:") else f"ent:{eid}" for eid in entity_ids]
        distances = self._graph.k_hop_bfs(seeds, max_hops=max_hops, undirected=True)

        doc_scores: dict[str, float] = defaultdict(float)
        doc_min_hop: dict[str, int] = {}
        for seed in seeds:
            if self._graph.get_node(seed) is None:
                continue
            local = self._graph.k_hop_bfs([seed], max_hops=max_hops, undirected=True)
            for node_id, hop in local.items():
                node = self._graph.get_node(node_id)
                if node is None or node.node_type != "document":
                    continue
                if node.label in excluded:
                    continue
                contribution = self._hop_decay ** max(hop - 1, 0)
                doc_scores[node.label] += contribution
                if node.label not in doc_min_hop or hop < doc_min_hop[node.label]:
                    doc_min_hop[node.label] = hop

        ranked = sorted(doc_scores.items(), key=lambda kv: (-kv[1], doc_min_hop[kv[0]], kv[0]))[:top_k]
        hits: list[SearchHit] = []
        for doc_id, score in ranked:
            node = self._graph.get_node(f"doc:{doc_id}")
            hits.append(
                SearchHit(
                    record_id=doc_id,
                    doc_id=doc_id,
                    score=round(score, 6),
                    metadata=dict(node.attributes) if node is not None else {},
                    score_components={
                        "graph_hop": round(score, 6),
                        "min_hop": float(distances.get(f"doc:{doc_id}", doc_min_hop[doc_id])),
                    },
                    source="knowledge_graph",
                )
            )
        return hits
