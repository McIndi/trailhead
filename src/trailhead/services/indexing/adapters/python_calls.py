"""Scope- and import-aware call resolution for the Python adapter.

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

logger = logging.getLogger(__name__)

EDGE_CALLS = "calls"
EXACT = "exact"
INFERRED = "inferred"

_FUNC_TYPES = ("function_definition", "async_function_definition")
_MAX_DEPTH = 8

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


def is_test_path(path: str) -> bool:
    """True for files that look like tests (by directory or file name)."""
    p = Path(path)
    if p.name.startswith("test_") or p.stem.endswith("_test") or p.name == "conftest.py":
        return True
    return any(part in ("test", "tests", "testing", "testsuite") for part in p.parts[:-1])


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


_COMPREHENSIONS = ("list_comprehension", "set_comprehension",
                   "dictionary_comprehension", "generator_expression")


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
        found: dict[str, Vertex] = {}
        if body is None:
            return found
        for child in body.children:
            node = child
            if child.type == "decorated_definition":
                node = child.child_by_field_name("definition") or next(
                    (c for c in child.children
                     if c.type in _FUNC_TYPES or c.type == "class_definition"), child)
            line = node.start_point[0] + 1
            if node.type in _FUNC_TYPES and line in funcs_by_line:
                found[funcs_by_line[line].properties["name"]] = funcs_by_line[line]
            elif node.type == "class_definition" and line in classes_by_line:
                found[classes_by_line[line].properties["name"]] = classes_by_line[line]
        return found

    methods_of: dict[str, dict[str, Vertex]] = {}

    def add_edge(caller: Vertex, callee: Vertex, resolution: str = EXACT) -> None:
        if callee.id == caller.id:
            return
        key = (caller.id, callee.id)
        if key not in seen:
            seen.add(key)
            graph.add_edge(EDGE_CALLS, caller, callee, resolution=resolution)

    def pend(caller: Vertex, item: tuple) -> None:
        caller.properties.setdefault("_pending_calls", []).append(item)

    def lookup(name: str, scopes: list[_Scope]) -> tuple:
        """Resolve *name* through the enclosing scopes.

        Returns ``("def", vertex)`` for a definition in the file,
        ``("import", binding)`` for a function-local import, ``("local",)``
        for any other local name, or ``("unknown",)`` (module-level imports
        and builtins are settled in finalize).
        """
        for scope in reversed(scopes):
            if scope.kind == "class":
                continue  # class bodies are not visible from their methods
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
        caller = next((s.vertex for s in reversed(scopes) if s.kind == "function"), None)
        if caller is None:
            return  # module- or class-level call: no calling function
        fn = node.child_by_field_name("function")
        if fn is None:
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

    def walk(node, scopes: list[_Scope]) -> None:
        t = node.type
        if t in ("import_statement", "import_from_statement"):
            return  # recorded by the pre-pass
        if t in _FUNC_TYPES:
            func_v = funcs_by_line.get(node.start_point[0] + 1)
            body = node.child_by_field_name("body")
            # Decorators, defaults and annotations run in the enclosing scope.
            for child in node.children:
                if child is not body:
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
            scope = _Scope("lambda", None, {}, names)
            for child in node.children:
                if child is not params:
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
        for child in node.children:
            walk(child, scopes)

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

def resolve_pending_calls(graph: PropertyGraph) -> None:
    """Resolve the calls that :func:`collect_calls` could not resolve alone."""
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
            symbols[edge.out_v.id].setdefault(edge.in_v.properties.get("name", ""), edge.in_v)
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

    def module_named(name: str) -> Vertex | None:
        found = by_qualname.get(name)
        return found[0] if found and len(found) == 1 else None

    def from_module_path(modname: str, rest: list[str], depth: int):
        i = 0
        while i < len(rest) and module_named(f"{modname}.{rest[i]}") is not None:
            modname = f"{modname}.{rest[i]}"
            i += 1
        module = module_named(modname)
        if module is None or i == len(rest):
            return None
        return resolve(module, rest[i:], depth + 1)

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
        if attr in _COMMON_METHOD_NAMES or attr.startswith("__"):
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
        if callee is None or callee.id == caller.id:
            return
        key = (caller.id, callee.id)
        if key in seen:
            return
        seen.add(key)
        graph.add_edge(EDGE_CALLS, caller, callee, resolution=resolution)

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
