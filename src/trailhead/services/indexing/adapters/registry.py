"""Global adapter registry — maps file extensions to LanguageAdapter instances."""
from __future__ import annotations

import logging
from pathlib import Path

from trailhead.services.indexing.graph import PropertyGraph, Vertex
from trailhead.services.indexing.adapters.base import LanguageAdapter
from trailhead.services.indexing.adapters.name_calls import resolve_name_calls

logger = logging.getLogger(__name__)

_registry: dict[str, list[LanguageAdapter]] = {}


def register(adapter: LanguageAdapter) -> None:
    """Register *adapter* for all its declared extensions."""
    for ext in adapter.extensions:
        _registry.setdefault(ext, []).append(adapter)
    logger.debug(
        "Registered %s for extensions: %s",
        type(adapter).__name__,
        ", ".join(sorted(adapter.extensions)),
    )


def get_adapter(path: Path) -> LanguageAdapter | None:
    """Return the adapter for *path*, or None if the extension is not registered."""
    candidates = _registry.get(path.suffix, [])
    for adapter in candidates:
        if adapter.matches(path):
            return adapter
    return None


def has_adapter(path: Path) -> bool:
    """Return True if some registered adapter will parse *path*."""
    return get_adapter(path) is not None


def supported_suffixes() -> frozenset[str]:
    """Return all file extensions with a registered adapter."""
    return frozenset(_registry)


def parse_file(path: Path, graph: PropertyGraph) -> Vertex:
    """Parse *path* using the appropriate registered adapter.

    Raises :exc:`ValueError` if no adapter is registered for the file's extension.
    """
    adapter = get_adapter(path)
    if adapter is None:
        raise ValueError(
            f"No language adapter registered for {path.suffix!r} files ({path})"
        )
    return adapter.parse(path, graph)


def finalize_file(graph: PropertyGraph) -> None:
    """Run each registered adapter's single-file finalize hook once."""
    seen: set[int] = set()
    for adapters in _registry.values():
        for adapter in adapters:
            if id(adapter) not in seen:
                seen.add(id(adapter))
                adapter.finalize_incremental(graph)
    resolve_name_calls(graph, infer=False)


def finalize_graph(graph: PropertyGraph) -> None:
    """Run each registered adapter's post-parse finalize hook once."""
    seen: set[int] = set()
    for adapters in _registry.values():
        for adapter in adapters:
            marker = id(adapter)
            if marker in seen:
                continue
            seen.add(marker)
            adapter.finalize(graph)
    resolve_name_calls(graph)
