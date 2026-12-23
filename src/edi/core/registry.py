"""Plugin registry and lightweight dependency injection container for EDI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from importlib import metadata as importlib_metadata
import threading
from typing import Any, TypeVar, cast

from edi.core.exceptions import DependencyResolutionError, RegistryError

__all__ = [
    "DependencyScope",
    "PluginEntry",
    "PluginMetadata",
    "PluginRegistry",
    "ServiceContainer",
    "ServiceDescriptor",
    "ServiceLifetime",
    "get_default_container",
    "get_default_registry",
]

T = TypeVar("T")


class ServiceLifetime(StrEnum):
    """Lifetime strategy managed by :class:`ServiceContainer`."""

    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


@dataclass(frozen=True, slots=True)
class PluginMetadata:
    """Descriptive metadata attached to a registered plugin."""

    name: str
    namespace: str
    version: str = "1.0.0"
    description: str = ""
    tags: tuple[str, ...] = ()
    enabled: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PluginEntry:
    """Registry binding combining metadata and the target class or factory."""

    metadata: PluginMetadata
    target: Any
    override_priority: int = 0


class PluginRegistry:
    """Thread-safe namespaced plugin registry with optional entry-point loading."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, dict[str, PluginEntry]] = {}

    def register(
        self,
        namespace: str,
        name: str,
        target: T,
        *,
        version: str = "1.0.0",
        description: str = "",
        tags: tuple[str, ...] = (),
        priority: int = 0,
        replace: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> T:
        """Register ``target`` under ``(namespace, name)``."""
        ns = namespace.strip().lower()
        key = name.strip().lower()
        if not ns or not key:
            raise RegistryError("Plugin namespace and name must be non-empty")
        meta = PluginMetadata(
            name=key,
            namespace=ns,
            version=version,
            description=description,
            tags=tags,
            extra=dict(extra) if extra else {},
        )
        entry = PluginEntry(metadata=meta, target=target, override_priority=priority)
        with self._lock:
            bucket = self._plugins.setdefault(ns, {})
            existing = bucket.get(key)
            if existing is not None:
                if not replace and priority <= existing.override_priority:
                    raise RegistryError(
                        f"Plugin '{ns}:{key}' is already registered",
                        details={"namespace": ns, "name": key},
                    )
            bucket[key] = entry
        return target

    def plugin(
        self,
        namespace: str,
        name: str,
        *,
        version: str = "1.0.0",
        description: str = "",
        tags: tuple[str, ...] = (),
        priority: int = 0,
        replace: bool = False,
    ) -> Callable[[T], T]:
        """Decorator registering a class or callable in the registry."""

        def decorator(target: T) -> T:
            return self.register(
                namespace,
                name,
                target,
                version=version,
                description=description,
                tags=tags,
                priority=priority,
                replace=replace,
            )

        return decorator

    def unregister(self, namespace: str, name: str) -> bool:
        ns = namespace.strip().lower()
        key = name.strip().lower()
        with self._lock:
            bucket = self._plugins.get(ns)
            if not bucket or key not in bucket:
                return False
            del bucket[key]
            return True

    def get(self, namespace: str, name: str) -> Any:
        entry = self.get_entry(namespace, name)
        return entry.target

    def get_entry(self, namespace: str, name: str) -> PluginEntry:
        ns = namespace.strip().lower()
        key = name.strip().lower()
        with self._lock:
            entry = self._plugins.get(ns, {}).get(key)
        if entry is None:
            raise RegistryError(
                f"Plugin '{ns}:{key}' is not registered",
                details={"namespace": ns, "name": key, "available": self.names(ns)},
            )
        return entry

    def create(self, namespace: str, name: str, *args: Any, **kwargs: Any) -> Any:
        """Instantiate or invoke a registered plugin target."""
        target = self.get(namespace, name)
        if not callable(target):
            raise RegistryError(
                f"Plugin '{namespace}:{name}' is not callable",
                details={"target_type": type(target).__name__},
            )
        return target(*args, **kwargs)

    def has(self, namespace: str, name: str) -> bool:
        with self._lock:
            return name.strip().lower() in self._plugins.get(namespace.strip().lower(), {})

    def names(self, namespace: str) -> list[str]:
        with self._lock:
            return sorted(self._plugins.get(namespace.strip().lower(), {}).keys())

    def namespaces(self) -> list[str]:
        with self._lock:
            return sorted(self._plugins.keys())

    def list_entries(self, namespace: str, *, tag: str | None = None) -> list[PluginEntry]:
        with self._lock:
            entries = list(self._plugins.get(namespace.strip().lower(), {}).values())
        if tag is not None:
            entries = [e for e in entries if tag in e.metadata.tags]
        return sorted(entries, key=lambda e: e.metadata.name)

    def load_entry_points(self, group: str, namespace: str, *, replace: bool = False) -> int:
        """Discover and register plugins advertised via Python entry points."""
        loaded = 0
        eps = importlib_metadata.entry_points(group=group)
        for ep in eps:
            target = ep.load()
            self.register(namespace, ep.name, target, replace=replace)
            loaded += 1
        return loaded

    def clear(self, namespace: str | None = None) -> None:
        with self._lock:
            if namespace is None:
                self._plugins.clear()
            else:
                self._plugins.pop(namespace.strip().lower(), None)


@dataclass(slots=True)
class ServiceDescriptor:
    """Binding descriptor stored in :class:`ServiceContainer`."""

    key: Any
    factory: Callable[[ServiceContainer], Any]
    lifetime: ServiceLifetime
    instance: Any = None
    has_instance: bool = False


class ServiceContainer:
    """Thread-safe dependency injection container with cycle detection."""

    def __init__(self, parent: ServiceContainer | None = None) -> None:
        self._parent = parent
        self._lock = threading.RLock()
        self._descriptors: dict[Any, ServiceDescriptor] = {}
        self._scoped_instances: dict[Any, Any] = {}
        self._resolution_stack = threading.local()

    def _get_stack(self) -> list[Any]:
        stack = getattr(self._resolution_stack, "items", None)
        if stack is None:
            stack = []
            self._resolution_stack.items = stack
        return cast("list[Any]", stack)

    def register_singleton(
        self,
        key: type[T] | str,
        factory: Callable[[ServiceContainer], T],
    ) -> None:
        with self._lock:
            self._descriptors[key] = ServiceDescriptor(
                key=key, factory=factory, lifetime=ServiceLifetime.SINGLETON
            )

    def register_instance(self, key: type[T] | str, instance: T) -> None:
        with self._lock:
            self._descriptors[key] = ServiceDescriptor(
                key=key,
                factory=lambda _c: instance,
                lifetime=ServiceLifetime.SINGLETON,
                instance=instance,
                has_instance=True,
            )

    def register_transient(
        self,
        key: type[T] | str,
        factory: Callable[[ServiceContainer], T],
    ) -> None:
        with self._lock:
            self._descriptors[key] = ServiceDescriptor(
                key=key, factory=factory, lifetime=ServiceLifetime.TRANSIENT
            )

    def register_scoped(
        self,
        key: type[T] | str,
        factory: Callable[[ServiceContainer], T],
    ) -> None:
        with self._lock:
            self._descriptors[key] = ServiceDescriptor(
                key=key, factory=factory, lifetime=ServiceLifetime.SCOPED
            )

    def is_registered(self, key: Any) -> bool:
        with self._lock:
            if key in self._descriptors:
                return True
        return self._parent.is_registered(key) if self._parent is not None else False

    def _find_descriptor(self, key: Any) -> tuple[ServiceDescriptor, ServiceContainer] | None:
        with self._lock:
            desc = self._descriptors.get(key)
            if desc is not None:
                return desc, self
        if self._parent is not None:
            return self._parent._find_descriptor(key)
        return None

    def resolve(self, key: type[T] | str) -> T:
        found = self._find_descriptor(key)
        if found is None:
            raise DependencyResolutionError(
                f"No dependency registered for {key!r}",
                details={"key": repr(key)},
            )
        descriptor, owner = found
        stack = self._get_stack()
        if key in stack:
            cycle = " -> ".join(repr(k) for k in [*stack, key])
            raise DependencyResolutionError(
                f"Circular dependency detected: {cycle}",
                details={"cycle": cycle},
            )

        if descriptor.lifetime is ServiceLifetime.SINGLETON:
            with owner._lock:
                if descriptor.has_instance:
                    return cast("T", descriptor.instance)
                stack.append(key)
                try:
                    instance = descriptor.factory(owner)
                finally:
                    stack.pop()
                descriptor.instance = instance
                descriptor.has_instance = True
                return cast("T", instance)

        if descriptor.lifetime is ServiceLifetime.SCOPED:
            with self._lock:
                if key in self._scoped_instances:
                    return cast("T", self._scoped_instances[key])
                stack.append(key)
                try:
                    instance = descriptor.factory(self)
                finally:
                    stack.pop()
                self._scoped_instances[key] = instance
                return cast("T", instance)

        stack.append(key)
        try:
            return cast("T", descriptor.factory(self))
        finally:
            stack.pop()

    def create_scope(self) -> DependencyScope:
        """Create a child scope sharing singleton bindings with isolated scoped instances."""
        return DependencyScope(ServiceContainer(parent=self))

    def clear(self) -> None:
        with self._lock:
            self._descriptors.clear()
            self._scoped_instances.clear()


class DependencyScope:
    """Context-managed dependency scope that clears scoped instances on exit."""

    def __init__(self, container: ServiceContainer) -> None:
        self.container = container

    def __enter__(self) -> ServiceContainer:
        return self.container

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.container._scoped_instances.clear()


_global_registry = PluginRegistry()
_global_container = ServiceContainer()


def get_default_registry() -> PluginRegistry:
    """Return the process-wide :class:`PluginRegistry`."""
    return _global_registry


def get_default_container() -> ServiceContainer:
    """Return the process-wide :class:`ServiceContainer`."""
    return _global_container
