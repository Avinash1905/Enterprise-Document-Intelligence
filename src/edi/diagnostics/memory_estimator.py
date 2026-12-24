"""Memory and disk capacity estimator for document corpora and vector indexes."""

from __future__ import annotations

from dataclasses import dataclass


_DTYPE_BYTES: dict[str, float] = {
    "float32": 4.0,
    "float16": 2.0,
    "bfloat16": 2.0,
    "int8": 1.0,
    "binary": 0.125,
}


@dataclass(frozen=True)
class CapacityInput:
    """Corpus and index sizing parameters."""

    document_count: int
    avg_chunks_per_doc: float = 12.0
    avg_chunk_bytes: int = 1200
    embedding_dim: int = 1536
    dtype: str = "float32"
    hnsw_m: int = 16
    metadata_bytes_per_chunk: int = 256
    replication_factor: int = 1


@dataclass(frozen=True)
class CapacityEstimate:
    """Estimated RAM and storage footprint broken down by component."""

    total_chunks: int
    raw_vectors_mb: float
    hnsw_graph_mb: float
    chunk_text_mb: float
    metadata_mb: float
    single_replica_ram_mb: float
    total_cluster_ram_mb: float
    recommended_node_ram_gb: float


def estimate_memory_footprint(params: CapacityInput) -> CapacityEstimate:
    """Estimate index memory footprint including HNSW graph overhead and replicas."""
    if params.document_count < 0:
        raise ValueError("document_count must be non-negative")
    if params.dtype not in _DTYPE_BYTES:
        raise ValueError(f"unsupported dtype '{params.dtype}'; expected one of {sorted(_DTYPE_BYTES)}")
    if params.embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")
    if params.replication_factor < 1:
        raise ValueError("replication_factor must be >= 1")

    bytes_per_dim = _DTYPE_BYTES[params.dtype]
    total_chunks = int(round(params.document_count * params.avg_chunks_per_doc))
    mib = float(1024 * 1024)

    raw_vec_bytes = total_chunks * params.embedding_dim * bytes_per_dim
    # Approximate HNSW neighbor list: 2 * M links * 4 bytes/id + 16B header per node
    hnsw_bytes = total_chunks * (params.hnsw_m * 2 * 4 + 16)
    text_bytes = total_chunks * params.avg_chunk_bytes
    meta_bytes = total_chunks * params.metadata_bytes_per_chunk

    single_ram_mb = (raw_vec_bytes + hnsw_bytes + meta_bytes) / mib
    cluster_ram_mb = single_ram_mb * params.replication_factor
    # Reserve 30% headroom for OS, query buffers, and compaction
    recommended_gb = round((cluster_ram_mb * 1.30) / 1024.0, 2)

    return CapacityEstimate(
        total_chunks=total_chunks,
        raw_vectors_mb=round(raw_vec_bytes / mib, 2),
        hnsw_graph_mb=round(hnsw_bytes / mib, 2),
        chunk_text_mb=round(text_bytes / mib, 2),
        metadata_mb=round(meta_bytes / mib, 2),
        single_replica_ram_mb=round(single_ram_mb, 2),
        total_cluster_ram_mb=round(cluster_ram_mb, 2),
        recommended_node_ram_gb=recommended_gb,
    )


def compare_quantization_options(
    document_count: int,
    *,
    avg_chunks_per_doc: float = 12.0,
    embedding_dim: int = 1536,
) -> dict[str, CapacityEstimate]:
    """Compare memory footprint across all supported vector quantization dtypes."""
    return {
        dtype: estimate_memory_footprint(
            CapacityInput(
                document_count=document_count,
                avg_chunks_per_doc=avg_chunks_per_doc,
                embedding_dim=embedding_dim,
                dtype=dtype,
            )
        )
        for dtype in ("float32", "float16", "int8", "binary")
    }
