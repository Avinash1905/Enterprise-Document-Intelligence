"""Local filesystem batch scanner, polling watcher, and ingestion connector."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import fnmatch
from pathlib import Path
import shutil

from edi.core.exceptions import ConnectorError, NotFoundError
from edi.core.models import IngestionSourceType
from edi.core.utils import guess_mime_type, safe_join_path
from edi.ingestion.base import BaseConnector, FetchedItem, SourceItem

__all__ = [
    "FileEventKind",
    "FileSnapshot",
    "LocalConnectorConfig",
    "LocalFileWatcher",
    "LocalFilesystemConnector",
    "WatchEvent",
]


class FileEventKind(StrEnum):
    """Filesystem change event types emitted by :class:`LocalFileWatcher`."""

    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    """Stat fingerprint used to detect created, modified, and removed files."""

    path: str
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class WatchEvent:
    """Detected change event for a watched local file."""

    kind: FileEventKind
    path: Path
    snapshot: FileSnapshot | None = None


@dataclass(frozen=True, slots=True)
class LocalConnectorConfig:
    """Configuration options for scanning and watching a local directory."""

    root_dir: str | Path
    recursive: bool = True
    include_patterns: tuple[str, ...] = ("*",)
    exclude_patterns: tuple[str, ...] = ("*.tmp", "*.part", "~$*")
    allowed_extensions: tuple[str, ...] = ()
    ignore_hidden: bool = True
    follow_symlinks: bool = False
    max_file_size_bytes: int | None = None
    processed_dir: str | Path | None = None
    min_age_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.min_age_seconds < 0:
            raise ValueError("min_age_seconds must be >= 0")


def _is_hidden_relative(root: Path, candidate: Path) -> bool:
    try:
        rel_parts = candidate.relative_to(root).parts
    except ValueError:
        return candidate.name.startswith(".")
    return any(part.startswith(".") for part in rel_parts)


def _matches_filters(root: Path, path: Path, config: LocalConnectorConfig) -> bool:
    if config.ignore_hidden and _is_hidden_relative(root, path):
        return False
    name = path.name
    if config.allowed_extensions:
        norm_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in config.allowed_extensions}
        if path.suffix.lower() not in norm_exts:
            return False
    if not any(fnmatch.fnmatch(name, pattern) for pattern in config.include_patterns):
        return False
    if any(fnmatch.fnmatch(name, pattern) for pattern in config.exclude_patterns):
        return False
    return True


def _iter_candidate_files(config: LocalConnectorConfig) -> Iterator[Path]:
    root = Path(config.root_dir).resolve()
    if not root.exists():
        raise NotFoundError(f"Ingestion directory does not exist: {root}", details={"path": str(root)})
    if not root.is_dir():
        raise ConnectorError(f"Ingestion root is not a directory: {root}", details={"path": str(root)})

    iterator = root.rglob("*") if config.recursive else root.glob("*")
    now_ts = datetime.now(tz=UTC).timestamp()

    for entry in sorted(iterator):
        if entry.is_symlink() and not config.follow_symlinks:
            continue
        if not entry.is_file():
            continue
        if not _matches_filters(root, entry, config):
            continue
        try:
            stat = entry.stat()
        except OSError:
            continue
        if config.max_file_size_bytes is not None and stat.st_size > config.max_file_size_bytes:
            continue
        if config.min_age_seconds > 0 and (now_ts - stat.st_mtime) < config.min_age_seconds:
            continue
        yield entry


class LocalFileWatcher:
    """Stat-based polling watcher detecting file additions, edits, and deletions."""

    def __init__(self, config: LocalConnectorConfig) -> None:
        self.config = config
        self._state: dict[str, FileSnapshot] = {}

    def snapshot(self) -> dict[str, FileSnapshot]:
        result: dict[str, FileSnapshot] = {}
        for path in _iter_candidate_files(self.config):
            try:
                st = path.stat()
            except OSError:
                continue
            key = str(path.resolve())
            result[key] = FileSnapshot(path=key, size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        return result

    def seed(self) -> int:
        """Capture baseline directory state without emitting events."""
        self._state = self.snapshot()
        return len(self._state)

    def poll(self) -> list[WatchEvent]:
        """Compare current directory state against the previous poll and return deltas."""
        current = self.snapshot()
        events: list[WatchEvent] = []

        for key, snap in sorted(current.items()):
            previous = self._state.get(key)
            if previous is None:
                events.append(WatchEvent(kind=FileEventKind.CREATED, path=Path(key), snapshot=snap))
            elif previous.size_bytes != snap.size_bytes or previous.mtime_ns != snap.mtime_ns:
                events.append(WatchEvent(kind=FileEventKind.MODIFIED, path=Path(key), snapshot=snap))

        for key in sorted(self._state):
            if key not in current:
                events.append(WatchEvent(kind=FileEventKind.DELETED, path=Path(key)))

        self._state = current
        return events


class LocalFilesystemConnector(BaseConnector):
    """Ingestion connector that scans a local directory tree safely."""

    def __init__(
        self,
        config: LocalConnectorConfig,
        *,
        name: str = "local",
    ) -> None:
        super().__init__(name=name, source_type=IngestionSourceType.LOCAL)
        self.config = config
        self.root = Path(config.root_dir).resolve()
        self.watcher = LocalFileWatcher(config)

    def _probe(self) -> None:
        if not self.root.is_dir():
            raise ConnectorError(f"Root directory not accessible: {self.root}")

    def list_items(self, *, limit: int | None = None) -> Iterator[SourceItem]:
        self._ensure_connected()
        count = 0
        for path in _iter_candidate_files(self.config):
            stat = path.stat()
            rel = path.relative_to(self.root).as_posix()
            yield SourceItem(
                source_id=rel,
                source_uri=path.as_uri(),
                source_type=IngestionSourceType.LOCAL,
                filename=path.name,
                size_bytes=stat.st_size,
                mime_type=guess_mime_type(path.name),
                etag=f"{stat.st_size}-{stat.st_mtime_ns}",
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                metadata={"relative_path": rel},
            )
            count += 1
            if limit is not None and count >= limit:
                break

    def list_changed_items(self) -> list[SourceItem]:
        """Return :class:`SourceItem` entries for newly created or modified files."""
        self._ensure_connected()
        items: list[SourceItem] = []
        for event in self.watcher.poll():
            if event.kind is FileEventKind.DELETED or not event.path.is_file():
                continue
            stat = event.path.stat()
            rel = event.path.relative_to(self.root).as_posix()
            items.append(
                SourceItem(
                    source_id=rel,
                    source_uri=event.path.as_uri(),
                    source_type=IngestionSourceType.LOCAL,
                    filename=event.path.name,
                    size_bytes=stat.st_size,
                    mime_type=guess_mime_type(event.path.name),
                    etag=f"{stat.st_size}-{stat.st_mtime_ns}",
                    modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
                    metadata={"relative_path": rel, "event": event.kind.value},
                )
            )
        return items

    def fetch_item(self, item: SourceItem) -> FetchedItem:
        self._ensure_connected()
        target = safe_join_path(self.root, item.source_id)
        if not target.is_file():
            raise NotFoundError(f"File not found: {target}", details={"source_id": item.source_id})
        try:
            data = target.read_bytes()
        except OSError as exc:
            raise ConnectorError(
                f"Failed to read local file {target}: {exc}",
                cause=exc,
                details={"source_id": item.source_id},
            ) from exc
        return FetchedItem(
            source=item,
            content=data,
            content_type=item.mime_type or guess_mime_type(target.name),
        )

    def acknowledge(self, item: SourceItem) -> None:
        if self.config.processed_dir is None:
            return
        src = safe_join_path(self.root, item.source_id)
        if not src.exists():
            return
        dest_root = Path(self.config.processed_dir).resolve()
        dest = safe_join_path(dest_root, item.source_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
