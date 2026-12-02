"""Scope- and import-aware call and reference resolution for the Python adapter.

Besides ``calls``, the same machinery builds ``references`` edges: a
function used as a value (a callback, a registry entry, a decorator, a
module- or class-level call, a name in ``__all__``, a
``"package.module:function"`` string).  Those are never inferred.  Values
of the form ``"package.module:function"`` in the nearest pyproject.toml
add a ``config_references`` property to the function they name.

Call edges are built in two passes.

**Parse time** (:func:`collect_calls`, one file at a time).  Each call site
inside a function is classified by the shape of its callee:

* ``name(...)`` — looked up through the enclosing function scopes and then
  the module's top-level definitions, following Python's scoping rules
  (class bodies are not visible from their methods; parameters and assigned
  names shadow outer definitions).
* ``self.name(...)`` / ``cls.name(...)`` — a method of the enclosing class.
* ``Class.name(...)`` — a method of a class defined in the file.
* ``super().name(...)`` — a method of a base class.
* ``mod.name(...)``, ``pkg.mod.name(...)`` — through the file's imports.
* ``anything_else.name(...)`` — the receiver's type is unknown.

Calls that resolve to a definition in the same file get an edge right away,
so incremental re-indexing of a single file keeps them.  Everything else is
recorded on the calling function vertex (``_pending_calls``; properties that
start with ``_`` are not persisted).

**Finalize** (:func:`resolve_pending_calls`, once per full index).  With every
file in the graph, the pending calls are resolved through imports (absolute,
relative, aliased, star and package re-exports) and base classes.

Calls on a receiver of unknown type are linked only when exactly one method
in the whole project has that name and the name is not a method of a builtin
or common standard library type (``get``, ``join``, ``read`` ...).  Those
edges carry ``{"resolution": "inferred"}``; all others carry
``{"resolution": "exact"}``.  Calls that cannot be resolved (builtins,
third-party libraries, ambiguous names) get no edge.  The previous behavior
linked every call to *any* function with the same bare name, which made
fan-in counts meaningless (``dict.get`` became a call to the project's
``get``).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import io
import logging
import pathlib
import queue
import re
import socket
import sqlite3
import subprocess
import threading
from pathlib import Path

from trailhead.services.indexing.graph import PropertyGraph, Vertex
from trailhead.services.indexing.paths import is_test_path

logger = logging.getLogger(__name__)

EDGE_CALLS = "calls"
EDGE_REFERENCES = "references"
EXACT = "exact"
INFERRED = "inferred"

_FUNC_TYPES = ("function_definition", "async_function_definition")
_MAX_DEPTH = 8
# The longest dotted name looked up by path for a namespace package.
_MAX_NAMESPACE_PARTS = 8

# Method names of builtin and common standard library types.  A call such as
# ``thing.get(...)`` on a receiver of unknown type is far more likely to be
# one of these than the project's only method called ``get``.
_COMMON_METHOD_NAMES: frozenset[str] = frozenset().union(*(
    dir(t)
    for t in (
        object, str, bytes, bytearray, list, dict, set, frozenset, tuple,
        int, float, complex, io.TextIOWrapper, io.BufferedReader,
        io.BufferedWriter, io.BytesIO, io.StringIO, pathlib.Path,
        threading.Thread, threading.Event, threading.Lock().__class__,
        threading.Condition, subprocess.Popen, logging.Logger,
        re.compile("").__class__, re.match("", "").__class__,
        datetime.datetime, datetime.date, datetime.timedelta,
        sqlite3.Connection, sqlite3.Cursor, socket.socket, queue.Queue,
        concurrent.futures.Future, concurrent.futures.Executor,
        argparse.ArgumentParser, collections.deque, collections.Counter,
        collections.OrderedDict, collections.defaultdict,
    )
))


# ── parse time ────────────────────────────────────────────────────────────────

def _text(node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def module_qualname(path: Path) -> tuple[str, str]:
    """Return ``(qualified module name, package used for relative imports)``.

    The name is built from the enclosing directories that contain an
    ``__init__.py``, so ``src/pkg/sub/mod.py`` is ``pkg.sub.mod``.
    """
    is_package = path.name == "__init__.py"
    parts = [] if is_package else [path.stem]
    directory = path.parent
    while (directory / "__init__.py").exists():
        parts.insert(0, directory.name)
        directory = directory.parent
    if not parts:  # a lone __init__.py outside any package
        parts = [path.parent.name]
    qualname = ".".join(parts)
    package = qualname if is_package else ".".join(parts[:-1])
    return qualname, package


def _dotted(node, source: bytes) -> list[str] | None:
    """Return ``["a", "b", "c"]`` for ``a.b.c``; None for any other shape."""
    if node.type == "identifier":
        return [_text(node, source)]
    if node.type == "attribute":
        obj = node.child_by_field_name("object")
        attr = node.child_by_field_name("attribute")
        head = _dotted(obj, source) if obj is not None else None
        if head is not None and attr is not None:
            return head + [_text(attr, source)]
    return None


def _absolute(module: str, level: int, package: str) -> str | None:
    """Resolve a relative import (``level`` leading dots) against *package*."""
    if level == 0:
        return module
    parts = package.split(".") if package else []
    if level - 1 > len(parts):
        return None
    base = parts[: len(parts) - (level - 1)]
    return ".".join(base + ([module] if module else [])) or None


def _record_import(node, source: bytes, package: str, bindings: dict, stars: list) -> None:
    if node.type == "import_statement":
        for child in node.children:
            if child.type == "dotted_name":
                # ``import a.b.c`` binds ``a``; ``a.b.c.f()`` is resolved later
                # by walking down the module path.
                name = _text(child, source)
                bindings[name.split(".")[0]] = ("module", name.split(".")[0])
            elif child.type == "aliased_import":
                name = child.child_by_field_name("name")
                alias = child.child_by_field_name("alias")
                if name is not None and alias is not None:
                    bindings[_text(alias, source)] = ("module", _text(name, source))
        return

    module_node = node.child_by_field_name("module_name")
    if module_node is None:
        return
    if module_node.type == "relative_import":
        level, module = 0, ""
        for child in module_node.children:
            if child.type == "import_prefix":
                level = _text(child, source).count(".")
            elif child.type == "dotted_name":
                module = _text(child, source)
        resolved = _absolute(module, level, package)
    else:
        resolved = _text(module_node, source)
    if not resolved:
        return

    for i, child in enumerate(node.children):
        if child.type == "wildcard_import":
            stars.append(resolved)
        elif node.field_name_for_child(i) == "name":
            if child.type == "aliased_import":
                name = child.child_by_field_name("name")
                alias = child.child_by_field_name("alias")
                if name is not None and alias is not None:
                    bindings[_text(alias, source)] = ("from", resolved, _text(name, source))
            elif child.type == "dotted_name":
                name = _text(child, source)
                bindings[name] = ("from", resolved, name)


def _local_names(func_node, source: bytes) -> set[str]:
    """Names bound in a function body: parameters and assignment targets.

    Nested function and class bodies are not searched (their names are their
    own).  Imports are left out on purpose: they are handled as bindings.
    """
    names: set[str] = set()

    def targets(node) -> None:
        if node.type == "identifier":
            names.add(_text(node, source))
        elif node.type in ("pattern_list", "tuple_pattern", "list_pattern",
                           "expression_list", "tuple", "list", "list_splat_pattern"):
            for child in node.children:
                targets(child)

    params = func_node.child_by_field_name("parameters")
    if params is not None:
        for child in params.children:
            if child.type == "identifier":
                names.add(_text(child, source))
            else:
                first = next((c for c in child.children if c.type == "identifier"), None)
                if first is not None:
                    names.add(_text(first, source))

    stack = list(func_node.child_by_field_name("body").children) \
        if func_node.child_by_field_name("body") is not None else []
    while stack:
        node = stack.pop()
        t = node.type
        if t in _FUNC_TYPES or t in ("class_definition", "lambda"):
            continue
        if t in ("assignment", "augmented_assignment"):
            left = node.child_by_field_name("left")
            if left is not None:
                targets(left)
        elif t == "for_statement":  # comprehension targets have their own scope
            left = node.child_by_field_name("left")
            if left is not None:
                targets(left)
        elif t == "as_pattern":
            alias = node.child_by_field_name("alias")
            if alias is not None:
                for child in alias.children or [alias]:
                    targets(child)
        elif t == "named_expression":
            name = node.child_by_field_name("name")
            if name is not None:
                targets(name)
        stack.extend(node.children)
    return names


# Identifiers in these positions name something being defined or bound,
# not a value being used, so they are never references.
_BINDING_PARENTS = frozenset({
    "parameters", "lambda_parameters", "list_splat_pattern",
    "dictionary_splat_pattern", "typed_parameter", "global_statement",
    "nonlocal_statement", "dotted_name", "aliased_import", "as_pattern_target",
    "type",
})
_NAMED_FIELD_PARENTS = frozenset({
    "function_definition", "async_function_definition", "class_definition",
    "default_parameter", "typed_default_parameter", "keyword_argument",
})
# Children of these nodes that are binding targets.
_TARGET_FIELDS = {
    "assignment": "left", "augmented_assignment": "left",
    "for_statement": "left", "for_in_clause": "left", "named_expression": "name",
}

# "package.module:attribute", the form of pyproject.toml entry points and of
# many plugin registries.
_MODULE_ATTR = re.compile(r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*):([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$")
_QUOTED_MODULE_ATTR = re.compile(r"[\"']([A-Za-z_][\w.]*:[A-Za-z_][\w.]*)[\"']")

def _toml_strings(text: str) -> list[str]:
    """Every string value in a TOML document, so commented-out lines don't
    count.  Uses tomllib (Python 3.11+); on 3.10 it falls back to quoted
    text with comments stripped."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        lines = []
        for line in text.splitlines():
            quote = None
            for i, char in enumerate(line):
                if quote:
                    if char == quote:
                        quote = None
                elif char in "\"'":
                    quote = char
                elif char == "#":
                    line = line[:i]
                    break
            lines.append(line)
        return _QUOTED_MODULE_ATTR.findall("\n".join(lines))
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    found: list[str] = []
    stack: list = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


_COMPREHENSIONS = ("list_comprehension", "set_comprehension",
                   "dictionary_comprehension", "generator_expression")


def _alternate(first: Vertex, second: Vertex) -> None:
    """Record that two definitions bind the same name in one scope, as with
    ``if WINDOWS: def main(): ... else: def main(): ...``.  A call to the
    name can reach either, so edges go to every definition in the group."""
    group = first.properties.get("_alternates") or [first]
    if all(v.id != second.id for v in group):
        group.append(second)
    for v in group:
        v.properties["_alternates"] = group


def _with_alternates(vertex: Vertex) -> list[Vertex]:
    return vertex.properties.get("_alternates") or [vertex]


def _same(a, b) -> bool:
    """Whether two tree-sitter nodes are the same node.

    Each access to a child returns a new Python object, so ``is`` is never
    true for nodes; compare their ids instead.
    """
    return a is not None and b is not None and a.id == b.id


class _Scope:
    """A lexical scope: what it defines, imports and otherwise binds."""

    __slots__ = ("kind", "vertex", "defs", "imports", "locals")

    def __init__(self, kind: str, vertex: Vertex | None, defs: dict,
                 local_names: set[str], imports: dict | None = None):
        self.kind = kind
        self.vertex = vertex
        self.defs = defs
        self.imports = imports or {}
        self.locals = local_names


def collect_calls(tree_root, graph: PropertyGraph, module_v: Vertex, source: bytes) -> None:
    """Parse-time pass: add same-file call edges and record the rest."""
    path = module_v.properties["path"]
    qualname, package = module_qualname(Path(path))

    funcs_by_line: dict[int, Vertex] = {}
    classes_by_line: dict[int, Vertex] = {}
    for v in graph.vertices():
        if v.properties.get("path") != path:
            continue
        if v.label == "function":
            funcs_by_line[v.properties["line"]] = v
        elif v.label == "class":
            classes_by_line[v.properties["line"]] = v

    bindings: dict[str, tuple] = {}  # module-level imports
    stars: list[str] = []
    # Imports inside a function bind names local to that function only.
    function_imports: dict[str, dict[str, tuple]] = {}
    seen: set[tuple[str, str]] = set()

    def defs_in(body) -> dict[str, Vertex]:
        """Functions and classes a scope defines, including ones nested in
        its if/for/while/with/try blocks (they bind in the same scope), but
        not ones inside other functions or classes."""
        found: dict[str, Vertex] = {}
        stack = list(reversed(body.children)) if body is not None else []
        while stack:
            child = stack.pop()
            node = child
            if child.type == "decorated_definition":
                node = child.child_by_field_name("definition") or next(
                    (c for c in child.children
                     if c.type in _FUNC_TYPES or c.type == "class_definition"), child)
            line = node.start_point[0] + 1
            vertex = None
            if node.type in _FUNC_TYPES:
                vertex = funcs_by_line.get(line)
            elif node.type == "class_definition":
                vertex = classes_by_line.get(line)
            if vertex is not None:
                name = vertex.properties["name"]
                if name in found and found[name].id != vertex.id \
                        and not _same(child.parent, body):
                    # Defined again inside an if/else/try branch: either
                    # definition may be the one bound when the scope runs.
                    _alternate(found[name], vertex)
                # A later definition directly in the scope's body replaces
                # any earlier one, as Python's last binding wins.
                found[name] = vertex
            elif node.type not in ("lambda",) + _COMPREHENSIONS:
                stack.extend(reversed(child.children))
        return found

    methods_of: dict[str, dict[str, Vertex]] = {}

    def add_edge(caller: Vertex, callee: Vertex, resolution: str = EXACT) -> None:
        for target in _with_alternates(callee):
            if target.id == caller.id:
                continue
            key = (caller.id, target.id)
            if key not in seen:
                seen.add(key)
                graph.add_edge(EDGE_CALLS, caller, target, resolution=resolution)

    def pend(caller: Vertex, item: tuple) -> None:
        caller.properties.setdefault("_pending_calls", []).append(item)

    ref_seen: set[tuple[str, str]] = set()
    ref_pending_seen: set[tuple] = set()

    def add_reference(source_v: Vertex, target: Vertex) -> None:
        for each in _with_alternates(target):
            if each.id == source_v.id or each.label != "function":
                continue
            key = (source_v.id, each.id)
            if key not in ref_seen:
                ref_seen.add(key)
                graph.add_edge(EDGE_REFERENCES, source_v, each, resolution=EXACT)

    def pend_reference(source_v: Vertex, item: tuple) -> None:
        key = (source_v.id, repr(item))
        if key not in ref_pending_seen:
            ref_pending_seen.add(key)
            source_v.properties.setdefault("_pending_refs", []).append(item)

    def reference_source(scopes: list[_Scope]) -> Vertex | None:
        for scope in reversed(scopes):
            if scope.vertex is not None and scope.kind in ("function", "class", "module"):
                return scope.vertex
        return None

    def handle_reference(chain: list[str], scopes: list[_Scope]) -> None:
        """A function used as a value: ``handler``, ``mod.fn``, ``self.run``."""
        source_v = reference_source(scopes)
        if source_v is None:
            return
        root = chain[0]
        if root in ("self", "cls") and len(chain) == 2:
            class_v = enclosing_class(scopes)
            if class_v is not None:
                found = method_here(class_v, chain[1])
                if found is not None:
                    add_reference(source_v, found)
                else:
                    pend_reference(source_v, ("class_attr", class_v.id, chain[1], False))
            return
        found = lookup(root, scopes)
        if found[0] == "local":
            return
        if found[0] == "def":
            target = found[1]
            if len(chain) == 1:
                add_reference(source_v, target)
            elif len(chain) == 2 and target.label == "class":
                method_v = method_here(target, chain[1])
                if method_v is not None:
                    add_reference(source_v, method_v)
                else:
                    pend_reference(source_v, ("class_attr", target.id, chain[1], False))
            return
        binding = found[1] if found[0] == "import" else None
        if len(chain) == 1:
            pend_reference(source_v, ("name", root, binding))
        else:
            pend_reference(source_v, ("dotted", list(chain), binding))

    def lookup(name: str, scopes: list[_Scope]) -> tuple:
        """Resolve *name* through the enclosing scopes.

        Returns ``("def", vertex)`` for a definition in the file,
        ``("import", binding)`` for a function-local import, ``("local",)``
        for any other local name, or ``("unknown",)`` (module-level imports
        and builtins are settled in finalize).
        """
        for depth, scope in enumerate(reversed(scopes)):
            if scope.kind == "class" and depth > 0:
                # A class's namespace is visible to code running directly in
                # its body, but not from its methods, lambdas or comprehensions.
                continue
            if name in scope.defs:
                return ("def", scope.defs[name])
            if name in scope.imports:
                return ("import", scope.imports[name])
            if name in scope.locals:
                return ("local",)
        return ("unknown",)

    def enclosing_class(scopes: list[_Scope]) -> Vertex | None:
        for scope in reversed(scopes):
            if scope.kind == "class":
                return scope.vertex
        return None

    def method_here(class_v: Vertex, name: str) -> Vertex | None:
        return methods_of.get(class_v.id, {}).get(name)

    def via_class(caller: Vertex, class_v: Vertex, attr: str, skip_self: bool = False) -> None:
        found = None if skip_self else method_here(class_v, attr)
        if found is not None:
            add_edge(caller, found)
        else:
            pend(caller, ("class_attr", class_v.id, attr, skip_self))

    def handle_call(node, scopes: list[_Scope]) -> None:
        fn = node.child_by_field_name("function")
        if fn is None:
            return
        caller = next((s.vertex for s in reversed(scopes) if s.kind == "function"), None)
        if caller is None:
            # A module- or class-level call (``@rule(...)``, ``app = make()``)
            # has no calling function; record it as a reference so the
            # function still counts as used.
            chain = _dotted(fn, source)
            if chain is not None:
                handle_reference(chain, scopes)
            return
        if fn.type == "identifier":
            name = _text(fn, source)
            found = lookup(name, scopes)
            if found[0] == "local":
                return  # calling a local variable or parameter
            if found[0] == "import":
                pend(caller, ("name", name, found[1]))
            elif found[0] == "unknown":
                pend(caller, ("name", name, None))
            elif found[1].label == "class":
                via_class(caller, found[1], "__init__")
            else:
                add_edge(caller, found[1])
            return
        if fn.type != "attribute":
            return
        attr_node = fn.child_by_field_name("attribute")
        obj = fn.child_by_field_name("object")
        if attr_node is None or obj is None:
            return
        attr = _text(attr_node, source)

        if obj.type == "call":
            inner = obj.child_by_field_name("function")
            if inner is not None and inner.type == "identifier" and _text(inner, source) == "super":
                class_v = enclosing_class(scopes)
                if class_v is not None:
                    pend(caller, ("class_attr", class_v.id, attr, True))
                return
            pend(caller, ("attr", attr))
            return

        chain = _dotted(obj, source)
        if chain is None:
            pend(caller, ("attr", attr))
            return
        root = chain[0]
        if root in ("self", "cls") and len(chain) == 1:
            class_v = enclosing_class(scopes)
            if class_v is not None:
                via_class(caller, class_v, attr)
                return
        found = lookup(root, scopes)
        if found[0] == "local":
            pend(caller, ("attr", attr))  # method on a local variable
        elif found[0] == "import":
            pend(caller, ("dotted", chain + [attr], found[1]))
        elif found[0] == "unknown":
            pend(caller, ("dotted", chain + [attr], None))
        elif found[1].label == "class" and len(chain) == 1:
            via_class(caller, found[1], attr)
        else:
            pend(caller, ("attr", attr))

    def walk(node, scopes: list[_Scope], callee: bool = False) -> None:
        t = node.type
        if t in ("import_statement", "import_from_statement"):
            return  # recorded by the pre-pass
        if t == "identifier":
            parent = node.parent
            if callee or parent is None or parent.type in _BINDING_PARENTS:
                return
            index = next(i for i, c in enumerate(parent.children) if c.id == node.id)
            field = parent.field_name_for_child(index)
            if parent.type in _NAMED_FIELD_PARENTS and field == "name":
                return
            handle_reference([_text(node, source)], scopes)
            return
        if t == "attribute":
            chain = _dotted(node, source)
            if chain is not None:
                if not callee:
                    handle_reference(chain, scopes)
                return
            obj = node.child_by_field_name("object")
            if obj is not None:
                walk(obj, scopes)
            return
        if t == "string" and not any(c.type == "interpolation" for c in node.children):
            # f-strings fall through so the calls in their {...} are walked.
            content = [c for c in node.children if c.type == "string_content"]
            if len(content) == 1:
                match = _MODULE_ATTR.match(_text(content[0], source))
                source_v = reference_source(scopes)
                if match and source_v is not None:
                    pend_reference(source_v, ("module_attr", match.group(1),
                                              match.group(2).split(".")))
            return
        if t == "assignment" and _text(node.child_by_field_name("left"), source) == "__all__" \
                if node.child_by_field_name("left") is not None else False:
            # Names listed in __all__ are the module's public API: used.
            right = node.child_by_field_name("right")
            for item in (right.children if right is not None else []):
                if item.type == "string":
                    content = [c for c in item.children if c.type == "string_content"]
                    if len(content) == 1:
                        handle_reference([_text(content[0], source)], scopes)
            if right is not None:
                walk(right, scopes)  # __all__ = make_exports() still calls make_exports
            return
        target_field = _TARGET_FIELDS.get(t)
        if target_field is not None:
            target = node.child_by_field_name(target_field)
            for child in node.children:
                if not _same(child, target):
                    walk(child, scopes)
            if target is not None:
                walk_target(target, scopes)
            return
        if t in _FUNC_TYPES:
            func_v = funcs_by_line.get(node.start_point[0] + 1)
            body = node.child_by_field_name("body")
            # Decorators, defaults and annotations run in the enclosing scope.
            for child in node.children:
                if not _same(child, body):
                    walk(child, scopes)
            if func_v is None or body is None:
                return
            scope = _Scope("function", func_v, defs_in(body), _local_names(node, source),
                           function_imports.get(func_v.id))
            for child in body.children:
                walk(child, scopes + [scope])
            return
        if t == "lambda":
            params = node.child_by_field_name("parameters")
            names = set()
            if params is not None:
                for child in params.children:
                    ident = child if child.type == "identifier" else next(
                        (c for c in child.children if c.type == "identifier"), None)
                    if ident is not None:
                        names.add(_text(ident, source))
            # Default values are evaluated where the lambda is defined.
            for param in (params.children if params is not None else []):
                if param.type in ("default_parameter", "typed_default_parameter"):
                    value = param.child_by_field_name("value")
                    if value is not None:
                        walk(value, scopes)
            scope = _Scope("lambda", None, {}, names)
            for child in node.children:
                if not _same(child, params):
                    walk(child, scopes + [scope])
            return
        if t in _COMPREHENSIONS:
            names = set()
            for clause in node.children:
                if clause.type == "for_in_clause":
                    left = clause.child_by_field_name("left")
                    stack = [left] if left is not None else []
                    while stack:
                        n = stack.pop()
                        if n.type == "identifier":
                            names.add(_text(n, source))
                        else:
                            stack.extend(n.children)
            scope = _Scope("comprehension", None, {}, names)
            for child in node.children:
                walk(child, scopes + [scope])
            return
        if t == "class_definition":
            class_v = classes_by_line.get(node.start_point[0] + 1)
            body = node.child_by_field_name("body")
            supers = node.child_by_field_name("superclasses")
            if supers is not None:
                walk(supers, scopes)
            if body is None:
                return
            scope = _Scope("class", class_v, defs_in(body) if class_v is not None else {}, set())
            for child in body.children:
                walk(child, scopes + [scope])
            return
        if t == "call":
            handle_call(node, scopes)
            function = node.child_by_field_name("function")
            for child in node.children:
                walk(child, scopes, callee=_same(child, function))
            return
        for child in node.children:
            walk(child, scopes)

    def walk_target(target, scopes: list[_Scope]) -> None:
        """Walk an assignment or loop target, skipping only the names it
        binds: in ``factory().value = 1`` or ``table[key(x)] = v`` the
        receiver and the index are evaluated and may call functions."""
        t = target.type
        if t == "identifier":
            return
        if t in ("pattern_list", "tuple_pattern", "list_pattern", "list_splat_pattern",
                 "expression_list", "tuple", "list", "parenthesized_expression"):
            for child in target.children:
                walk_target(child, scopes)
            return
        if t == "attribute":
            receiver = target.child_by_field_name("object")
            if receiver is not None:
                walk(receiver, scopes)
            return
        if t == "subscript":
            for child in target.children:
                walk(child, scopes)
            return
        walk(target, scopes)

    # Imports (module-level ones, and each function's own) and every class's
    # methods and bases are recorded before any call is classified, so the
    # order of definitions in the file doesn't matter.
    def prepass(node, target: dict) -> None:
        if node.type in ("import_statement", "import_from_statement"):
            _record_import(node, source, package, target, stars)
            return
        if node.type in _FUNC_TYPES:
            func_v = funcs_by_line.get(node.start_point[0] + 1)
            if func_v is not None:
                local = function_imports.setdefault(func_v.id, {})
                for child in node.children:
                    prepass(child, local)
                return
        if node.type == "class_definition":
            class_v = classes_by_line.get(node.start_point[0] + 1)
            if class_v is not None:
                supers = node.child_by_field_name("superclasses")
                bases = []
                for child in (supers.children if supers is not None else []):
                    chain = _dotted(child, source)
                    if chain:
                        bases.append(chain)
                class_v.properties["_bases"] = bases
                methods_of[class_v.id] = {
                    n: v for n, v in defs_in(node.child_by_field_name("body")).items()
                    if v.label == "function"
                }
        for child in node.children:
            prepass(child, target)

    prepass(tree_root, bindings)
    module_scope = _Scope("module", module_v, defs_in(tree_root), set())
    for child in tree_root.children:
        walk(child, [module_scope])

    module_v.properties["_py_module"] = {
        "qualname": qualname,
        "bindings": bindings,
        "stars": stars,
    }


# ── finalize ──────────────────────────────────────────────────────────────────

def resolve_pending_calls(graph: PropertyGraph, *, infer: bool = True) -> None:
    """Resolve the calls that :func:`collect_calls` could not resolve alone.

    With ``infer=False`` (re-indexing one file, where "the only method with
    this name" would be judged on that file alone) no call is inferred.
    """
    inferring = infer
    modules = [v for v in graph.vertices("module") if "_py_module" in v.properties]
    if not modules:
        return

    by_qualname: dict[str, list[Vertex]] = {}
    module_by_path: dict[str, Vertex] = {}
    for m in modules:
        by_qualname.setdefault(m.properties["_py_module"]["qualname"], []).append(m)
        module_by_path[m.properties["path"]] = m

    symbols: dict[str, dict[str, Vertex]] = {m.id: {} for m in modules}
    class_module: dict[str, Vertex] = {}
    for edge in graph.edges("defines"):
        if edge.out_v.id in symbols and edge.in_v.label in ("function", "class"):
            # Later definitions replace earlier ones (conditional alternatives
            # are linked through _alternates).
            symbols[edge.out_v.id][edge.in_v.properties.get("name", "")] = edge.in_v
            if edge.in_v.label == "class":
                class_module[edge.in_v.id] = edge.out_v

    methods: dict[str, dict[str, Vertex]] = {}
    # Candidates for inferred calls: every Python method, and separately the
    # ones outside test code (production code never calls into its tests).
    methods_by_name: dict[str, list[Vertex]] = {}
    product_methods_by_name: dict[str, list[Vertex]] = {}
    for edge in graph.edges("has_method"):
        if edge.out_v.label != "class":
            continue
        name = edge.in_v.properties.get("name", "")
        methods.setdefault(edge.out_v.id, {})[name] = edge.in_v
        path = edge.in_v.properties.get("path")
        if path in module_by_path:
            methods_by_name.setdefault(name, []).append(edge.in_v)
            if not is_test_path(path):
                product_methods_by_name.setdefault(name, []).append(edge.in_v)

    vertices = {v.id: v for v in graph.vertices("class")}
    seen = {(e.out_v.id, e.in_v.id) for e in graph.edges(EDGE_CALLS)}
    ref_seen = {(e.out_v.id, e.in_v.id) for e in graph.edges(EDGE_REFERENCES)}

    # Namespace packages (PEP 420) have no __init__.py, so a module in one is
    # named by its file alone ("core" for pkg/core.py) while code imports it
    # as pkg.core. Python finds it from whichever directory is on sys.path;
    # here a dotted name of two or more parts is looked up by the end of
    # the module's path, and used when exactly one module matches.
    by_path_suffix: dict[str, list[Vertex]] = {}
    for m in modules:
        path = Path(m.properties["path"])
        parts = list(path.parent.parts) if path.name == "__init__.py" else [*path.parent.parts, path.stem]
        for size in range(2, min(len(parts), _MAX_NAMESPACE_PARTS) + 1):
            by_path_suffix.setdefault(".".join(parts[-size:]), []).append(m)

    def module_named(name: str) -> Vertex | None:
        found = by_qualname.get(name)
        if found:
            return found[0] if len(found) == 1 else None
        found = by_path_suffix.get(name) if "." in name else None
        return found[0] if found and len(found) == 1 else None

    def from_module_path(modname: str, rest: list[str], depth: int):
        # The longest prefix that is a module, leaving at least one name to
        # look up in it. A namespace package is no module itself, so
        # pkg.sub.deep.leaf can skip pkg and pkg.sub.
        for i in range(len(rest) - 1, -1, -1):
            module = module_named(".".join([modname, *rest[:i]]))
            if module is not None:
                return resolve(module, rest[i:], depth + 1)
        return None

    def via_binding(module: Vertex, binding: tuple, rest: list[str], depth: int):
        if binding[0] == "module":
            return from_module_path(binding[1], rest, depth)
        _, source_module, imported = binding
        if module_named(f"{source_module}.{imported}") is not None:
            return from_module_path(f"{source_module}.{imported}", rest, depth)
        target = module_named(source_module)
        if target is None or target is module:
            return None
        return resolve(target, [imported] + rest, depth + 1)

    def resolve(module: Vertex, chain: list[str], depth: int = 0):
        """Return ``(symbol vertex, unresolved attribute chain)`` or None."""
        if depth > _MAX_DEPTH or not chain:
            return None
        name, rest = chain[0], chain[1:]
        local = symbols.get(module.id, {}).get(name)
        if local is not None:
            return local, rest
        info = module.properties["_py_module"]
        binding = info["bindings"].get(name)
        if binding is not None:
            return via_binding(module, binding, rest, depth)
        for star in info["stars"]:
            target = module_named(star)
            if target is not None and target is not module:
                found = resolve(target, chain, depth + 1)
                if found is not None:
                    return found
        return None

    def bases(class_v: Vertex) -> list[Vertex]:
        module = class_module.get(class_v.id)
        found = []
        if module is None:
            return found
        for chain in class_v.properties.get("_bases", []):
            hit = resolve(module, chain)
            if hit is not None and hit[0].label == "class" and not hit[1]:
                found.append(hit[0])
        return found

    def method(class_v: Vertex, name: str, skip_self: bool = False) -> Vertex | None:
        todo = bases(class_v) if skip_self else [class_v]
        visited: set[str] = set()
        while todo:
            current = todo.pop(0)
            if current.id in visited or len(visited) > 64:
                continue
            visited.add(current.id)
            hit = methods.get(current.id, {}).get(name)
            if hit is not None:
                return hit
            todo.extend(bases(current))
        return None

    def callable_of(hit) -> Vertex | None:
        if hit is None:
            return None
        symbol, rest = hit
        if symbol.label == "function":
            return symbol if not rest else None
        if symbol.label == "class":
            if not rest:
                return method(symbol, "__init__")
            if len(rest) == 1:
                return method(symbol, rest[0])
        return None

    def infer(attr: str, from_test: bool) -> Vertex | None:
        if not inferring or attr in _COMMON_METHOD_NAMES or attr.startswith("__"):
            return None
        pool = methods_by_name if from_test else product_methods_by_name
        candidates = pool.get(attr, [])
        if len(candidates) != 1:
            return None
        # A production caller must not be inferred to call a method that is
        # only unique because test code defines others with the same name.
        if not from_test and len(methods_by_name.get(attr, [])) != 1:
            return None
        return candidates[0]

    def add(caller: Vertex, callee: Vertex | None, resolution: str) -> None:
        if callee is None:
            return
        for target in _with_alternates(callee):
            key = (caller.id, target.id)
            if target.id == caller.id or key in seen:
                continue
            seen.add(key)
            graph.add_edge(EDGE_CALLS, caller, target, resolution=resolution)

    # The alternative-definition groups hold Vertex objects; they are only
    # needed while edges are added, so drop them once finalize is done.
    def drop_alternates() -> None:
        for v in graph.vertices():
            v.properties.pop("_alternates", None)

    exact = inferred = 0
    for caller in graph.vertices("function"):
        pending = caller.properties.pop("_pending_calls", None)
        if not pending:
            continue
        module = module_by_path.get(caller.properties.get("path"))
        if module is None:
            continue
        info = module.properties["_py_module"]
        from_test = is_test_path(caller.properties.get("path", ""))
        for item in pending:
            kind = item[0]
            callee = None
            resolution = EXACT
            if kind == "name":
                local_binding = item[2]
                callee = callable_of(
                    via_binding(module, local_binding, [], 0) if local_binding
                    else resolve(module, [item[1]]))
            elif kind == "dotted":
                chain, local_binding = item[1], item[2]
                callee = callable_of(
                    via_binding(module, local_binding, chain[1:], 0) if local_binding
                    else resolve(module, chain))
                known_root = local_binding is not None \
                    or chain[0] in info["bindings"] \
                    or chain[0] in symbols.get(module.id, {})
                if callee is None and not known_root:
                    callee, resolution = infer(chain[-1], from_test), INFERRED
            elif kind == "class_attr":
                class_v = vertices.get(item[1])
                if class_v is not None:
                    callee = method(class_v, item[2], skip_self=item[3])
            elif kind == "attr":
                callee, resolution = infer(item[1], from_test), INFERRED
            if callee is not None:
                add(caller, callee, resolution)
                if resolution == EXACT:
                    exact += 1
                else:
                    inferred += 1
    logger.debug("Resolved %d cross-file and %d inferred Python calls", exact, inferred)

    # References: same resolution, but never inferred, and only to functions.
    references = 0
    for source_v in graph.vertices():
        pending = source_v.properties.pop("_pending_refs", None)
        if not pending:
            continue
        module = module_by_path.get(source_v.properties.get("path"))
        if module is None:
            continue
        for item in pending:
            kind, hit = item[0], None
            if kind == "name":
                hit = (via_binding(module, item[2], [], 0) if item[2]
                       else resolve(module, [item[1]]))
            elif kind == "dotted":
                hit = (via_binding(module, item[2], item[1][1:], 0) if item[2]
                       else resolve(module, item[1]))
            elif kind == "class_attr":
                class_v = vertices.get(item[1])
                found = method(class_v, item[2]) if class_v is not None else None
                hit = (found, []) if found is not None else None
            elif kind == "module_attr":
                hit = from_module_path(item[1], item[2], 0) \
                    if module_named(item[1]) is None else resolve(module_named(item[1]), item[2])
            if hit is None:
                continue
            symbol, rest = hit
            if symbol.label == "class" and len(rest) == 1:
                symbol, rest = method(symbol, rest[0]), []
            if symbol is None or rest or symbol.label != "function" or symbol.id == source_v.id:
                continue
            for target in _with_alternates(symbol):
                key = (source_v.id, target.id)
                if target.id == source_v.id or key in ref_seen or target.label != "function":
                    continue
                ref_seen.add(key)
                graph.add_edge(EDGE_REFERENCES, source_v, target, resolution=EXACT)
                references += 1
    logger.debug("Resolved %d cross-file Python references", references)

    # "package.module:name" values in the pyproject.toml nearest to each
    # module (entry points, plugin declarations) mark functions as used.
    pyprojects: dict[Path, Path | None] = {}

    def nearest_pyproject(directory: Path) -> Path | None:
        trail = []
        while directory not in pyprojects:
            trail.append(directory)
            if (directory / "pyproject.toml").is_file():
                pyprojects[directory] = directory / "pyproject.toml"
                break
            if directory.parent == directory:
                pyprojects[directory] = None
                break
            directory = directory.parent
        found = pyprojects[directory]
        for d in trail:
            pyprojects[d] = found
        return found

    configs = {nearest_pyproject(Path(path).parent) for path in module_by_path}
    for config in sorted(c for c in configs if c is not None):
        try:
            text = config.read_text(encoding="utf-8")
        except OSError:
            continue
        for value in _toml_strings(text):
            match = _MODULE_ATTR.match(value)
            if not match:
                continue
            module_name, attrs = match.group(1), match.group(2).split(".")
            target_module = module_named(module_name)
            hit = resolve(target_module, attrs) if target_module is not None \
                else from_module_path(module_name, attrs, 0)
            if hit is None:
                continue
            symbol, rest = hit
            if symbol.label == "class" and len(rest) == 1:
                symbol, rest = method(symbol, rest[0]), []
            if symbol is None or rest:
                continue
            for target in _with_alternates(symbol):  # if/else definitions: every one
                refs = target.properties.setdefault("config_references", [])
                if str(config) not in refs:
                    refs.append(str(config))
    drop_alternates()
