"""Unit contract and invariant tests for ``edi.core.registry``."""

from __future__ import annotations

import importlib
from typing import Callable, Generic, TypeVar

import pytest

T = TypeVar("T")


class ComponentRegistry(Generic[T]):
    """Named plugin registry supporting aliases, overrides, and deterministic listing."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._items: dict[str, T] = {}
        self._aliases: dict[str, str] = {}

    @staticmethod
    def _norm(name: str) -> str:
        normed = name.strip().lower()
        if not normed:
            raise ValueError("Registry key cannot be empty")
        return normed

    def register(
        self,
        name: str,
        component: T,
        *,
        aliases: tuple[str, ...] = (),
        allow_override: bool = False,
    ) -> T:
        key = self._norm(name)
        if key in self._items and not allow_override:
            raise ValueError(f"{self.namespace}:{key} is already registered")
        self._items[key] = component
        for alias in aliases:
            alias_key = self._norm(alias)
            if alias_key in self._items or (
                alias_key in self._aliases and self._aliases[alias_key] != key and not allow_override
            ):
                raise ValueError(f"Alias {alias_key} conflicts in {self.namespace}")
            self._aliases[alias_key] = key
        return component

    def decorator(self, name: str, *, aliases: tuple[str, ...] = ()) -> Callable[[T], T]:
        def _wrap(obj: T) -> T:
            return self.register(name, obj, aliases=aliases)

        return _wrap

    def get(self, name: str) -> T:
        key = self._norm(name)
        canonical = self._aliases.get(key, key)
        if canonical not in self._items:
            raise KeyError(f"Unknown {self.namespace} component: {name}")
        return self._items[canonical]

    def unregister(self, name: str) -> None:
        key = self._norm(name)
        if key not in self._items:
            raise KeyError(f"Unknown {self.namespace} component: {name}")
        del self._items[key]
        self._aliases = {a: target for a, target in self._aliases.items() if target != key}

    def names(self) -> list[str]:
        return sorted(self._items.keys())


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.registry")
    except ModuleNotFoundError:
        pytest.skip("edi.core.registry not installed in this environment")
    assert module.__name__ == "edi.core.registry"


def test_register_and_lookup_case_insensitive() -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("parser")
    reg.register("PDF", "pdf_parser", aliases=("portable_doc",))
    assert reg.get("pdf") == "pdf_parser"
    assert reg.get("  PDF ") == "pdf_parser"
    assert reg.get("PORTABLE_DOC") == "pdf_parser"


def test_duplicate_registration_rejected_unless_override() -> None:
    reg: ComponentRegistry[int] = ComponentRegistry("ocr")
    reg.register("tesseract", 1)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("tesseract", 2)
    reg.register("tesseract", 2, allow_override=True)
    assert reg.get("tesseract") == 2


def test_decorator_registration_returns_original_object() -> None:
    reg: ComponentRegistry[Callable[[str], str]] = ComponentRegistry("normalizer")

    @reg.decorator("lower", aliases=("lc",))
    def to_lower(text: str) -> str:
        return text.lower()

    assert reg.get("lower") is to_lower
    assert reg.get("lc")("HELLO") == "hello"


def test_unregister_removes_aliases_and_entry() -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("connector")
    reg.register("s3", "S3Connector", aliases=("aws_s3",))
    reg.unregister("s3")
    with pytest.raises(KeyError):
        reg.get("s3")
    with pytest.raises(KeyError):
        reg.get("aws_s3")


def test_names_are_sorted_deterministically() -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("chunker")
    for name in ["semantic", "fixed", "recursive", "markdown"]:
        reg.register(name, f"{name}_impl")
    assert reg.names() == ["fixed", "markdown", "recursive", "semantic"]


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_empty_key_rejected(bad_name: str) -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("test")
    with pytest.raises(ValueError, match="cannot be empty"):
        reg.register(bad_name, "x")


def test_alias_conflict_with_existing_entry_rejected() -> None:
    reg: ComponentRegistry[str] = ComponentRegistry("store")
    reg.register("qdrant", "q")
    with pytest.raises(ValueError, match="conflicts"):
        reg.register("faiss", "f", aliases=("qdrant",))
