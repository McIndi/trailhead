"""Abstract base class and shared utilities for language adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from trailhead.services.indexing.graph import PropertyGraph, Vertex


def _node_text(node, source: bytes) -> str:
    """Return the source text spanned by *node*."""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _complexity(root_node, branching_types: frozenset[str]) -> int:
    """Compute a McCabe-style cyclomatic complexity for a function node.

    Starts at 1 and adds 1 for each descendant node whose type is in
    *branching_types*.
    """
    count = 1
    stack = [root_node]
    while stack:
        n = stack.pop()
        if n.type in branching_types:
            count += 1
        stack.extend(n.children)
    return count


def _preceding_doc_comment(node, source: bytes, *, prefixes: tuple[str, ...] = ("/**", "///", "//", "#")) -> str | None:
    """Return a doc comment that immediately precedes *node* in the parent's child list.

    Only comments whose stripped text starts with one of *prefixes* are returned,
    so ordinary implementation comments are excluded.  Returns None when no
    qualifying comment is found.
    """
    parent = node.parent
    if parent is None:
        return None
    siblings = parent.children
    idx = next((i for i, c in enumerate(siblings) if c.id == node.id), None)
    if idx is None or idx == 0:
        return None
    prev = siblings[idx - 1]
    if prev.type not in ("comment", "line_comment", "block_comment", "multiline_comment"):
        return None
    text = _node_text(prev, source).strip()
    if any(text.startswith(p) for p in prefixes):
        return text
    return None


def _collect_calls_ts(
    tree_root,
    graph: PropertyGraph,
    module_v: Vertex,
    source: bytes,
    *,
    func_node_types: frozenset[str],
    call_node_types: frozenset[str],
    get_callee_name: Callable,
) -> None:
    """Generic call collector for tree-sitter adapters.

    Walks *tree_root* tracking the innermost enclosing function vertex
    (looked up by file path + start line).  For every node whose type is in
    *call_node_types* found inside a function body, calls
    *get_callee_name(call_node, source)* to extract a bare function/method
    name and records the call on the enclosing function.  The calls become
    ``calls`` edges once every file is parsed
    (:func:`~trailhead.services.indexing.adapters.name_calls.resolve_name_calls`).

    Args:
        func_node_types: Tree-sitter node types that introduce a new function
            scope (e.g. ``{"function_declaration", "method_declaration"}``).
        call_node_types: Tree-sitter node types for call sites
            (e.g. ``{"call_expression"}``).
        get_callee_name: ``(call_node, source) -> str | None`` — extracts the
            bare callee name from a call node.  Return ``None`` to skip.
    """
    from trailhead.services.indexing.adapters.name_calls import is_qualified_call, record_call

    file_path = module_v.properties["path"]
    caller_by_line: dict[int, Vertex] = {
        v.properties["line"]: v
        for v in graph.vertices("function")
        if v.properties.get("path") == file_path and "line" in v.properties
    }

    def _walk(node, caller_v: Vertex | None) -> None:
        t = node.type
        if t in func_node_types:
            caller_v = caller_by_line.get(node.start_point[0] + 1, caller_v)
        elif t in call_node_types and caller_v is not None:
            name = get_callee_name(node, source)
            if name:
                record_call(caller_v, name, is_qualified_call(node))
        # Recurse so nested calls (e.g. f(g(x))) are also captured.
        for child in node.children:
            _walk(child, caller_v)

    _walk(tree_root, None)


def _add_external(name: str, module_v: Vertex, graph: PropertyGraph) -> None:
    """Add an import edge from *module_v* to a shared external vertex for *name*."""
    existing = next(
        (v for v in graph.vertices("external") if v.properties.get("name") == name),
        None,
    )
    target = existing or graph.add_vertex("external", name=name)
    graph.add_edge("imports", module_v, target)


class LanguageAdapter(ABC):
    """Parse source files of a specific language into a PropertyGraph.

    Subclasses must define a class-level ``extensions`` frozenset and implement
    :meth:`parse`.  Optionally override :meth:`is_available` to report whether
    the required tree-sitter language package is installed.
    """

    extensions: frozenset[str]

    @classmethod
    def is_available(cls) -> bool:
        """Return True if the required tree-sitter language package is installed."""
        return True

    @classmethod
    def matches(cls, path: Path) -> bool:
        """Return True when this adapter should handle *path*.

        Called only after the file extension already matched. Adapters that own
        an extension outright should keep the default behavior and return True.
        Adapters sharing a generic extension can override this hook and inspect
        path shape and/or file contents.
        """
        return True

    @abstractmethod
    def parse(self, path: Path, graph: PropertyGraph) -> Vertex:
        """Parse *path*, populate *graph*, and return the module vertex."""
        ...

    @classmethod
    def call_family(cls) -> str:
        """Return the family of languages whose functions may call each other.

        Calls linked by name (:mod:`.name_calls`) stay within a family.
        The default is the adapter's own language.
        """
        return cls.__name__

    def finalize(self, graph: PropertyGraph) -> None:
        """Finalize graph-level relationships after all files are parsed.

        Most adapters do not need a post-pass. Adapters that resolve cross-file
        references can override this hook.
        """
        return None

    def finalize_incremental(self, graph: PropertyGraph) -> None:
        """Finalize a graph holding the one file being re-indexed.

        Called by incremental re-indexing instead of :meth:`finalize`.
        Override it to restore what :meth:`finalize` adds that the single
        file is enough for; the default does nothing.
        """
        return None
