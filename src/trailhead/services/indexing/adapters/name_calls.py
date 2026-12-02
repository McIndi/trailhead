"""Call edges by name, for the tree-sitter languages other than Python.

These adapters do not resolve imports, so a call is linked by the name of
the function it calls. Two passes, like the Python resolver
(:mod:`python_calls`):

**Collect** (:func:`record_call`, while a file is parsed).  Each call site is
recorded on the calling function vertex as ``_pending_name_calls``: the
callee's name and whether the call is *qualified*, that is made on a
receiver or a path (``obj.get()``, ``Foo::new()``, ``pkg.Run()``) rather
than on a bare name (``helper()``).

**Resolve** (:func:`resolve_name_calls`, once the files are parsed).

* A function defined in the caller's own file wins. A bare call is linked
  to every function of that name in the file (overloads), with
  ``resolution`` "exact" when there is one and "inferred" when there are
  several. A qualified call is linked only when the file has exactly one
  function of that name ("inferred"): the receiver may be of another type.
* Otherwise, with ``infer``, the call is linked to a function in another
  file of the same language family when exactly one function in that
  family has the name ("inferred"). A qualified call is not linked this way
  when the name is a common method name (``get``, ``push``, ``ToString``...),
  and production code is never linked to test code this way.
* A call is never linked to a function of another language family. The
  families are the adapters' ``call_family`` (JavaScript and TypeScript are
  one family, C and C++ another).

Incremental re-indexing holds one file, so it links only within the file
(``infer=False``), as the Python resolver does.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from trailhead.services.indexing.graph import PropertyGraph, Vertex
from trailhead.services.indexing.paths import is_test_path

_PENDING = "_pending_name_calls"

# Method names that many types have, in any of the languages. A qualified
# call to one of them says nothing about which function it reaches.
_COMMON_METHOD_NAMES: frozenset[str] = frozenset(name.lower() for name in (
    # collections and strings
    "get", "set", "add", "put", "push", "pop", "shift", "unshift", "insert",
    "append", "extend", "remove", "delete", "clear", "has", "contains",
    "includes", "indexOf", "find", "findIndex", "filter", "map", "flatMap",
    "reduce", "forEach", "each", "some", "every", "sort", "reverse", "slice",
    "splice", "concat", "join", "split", "trim", "replace", "match", "search",
    "substring", "startsWith", "endsWith", "keys", "values", "entries",
    "items", "size", "length", "count", "len", "first", "last", "at",
    "iter", "into_iter", "collect", "unwrap", "expect", "clone", "copy",
    "equals", "hashCode", "compareTo", "toString", "valueOf", "toJSON",
    "GetHashCode", "Equals", "ToString", "Contains", "Add", "Remove", "Get",
    # promises, events, streams, files
    "then", "catch", "finally", "resolve", "reject", "on", "off", "once",
    "emit", "dispatchEvent", "addEventListener", "removeEventListener",
    "send", "write", "read", "close", "open", "flush", "next", "done",
    # objects and lifecycles
    "new", "from", "of", "create", "build", "init", "start", "stop", "run",
    "call", "apply", "bind", "update", "save", "load", "parse", "format",
    "render", "handle", "process", "execute", "lock", "unlock", "wait",
    "notify", "close", "dispose", "Dispose",
    # logging and printing
    "log", "debug", "info", "warn", "warning", "error", "print", "println",
    "printf", "Println", "Printf", "Errorf", "Sprintf", "WriteLine",
    # tests
    "test", "exec",
))

# Fields that a call node uses for its receiver or path.
_RECEIVER_FIELDS = ("object", "receiver", "scope")
# Types of a call's function node that are a bare name.
_BARE_NAME_TYPES = frozenset({"identifier", "name", "simple_identifier", "command_name", "word"})


def is_qualified_call(call_node) -> bool:
    """Return True when *call_node* calls through a receiver or a path."""
    for field in _RECEIVER_FIELDS:
        if call_node.child_by_field_name(field) is not None:
            return True
    func = call_node.child_by_field_name("function")
    return func is not None and func.type not in _BARE_NAME_TYPES


def record_call(caller: Vertex, name: str, qualified: bool) -> None:
    """Record a call from *caller* to the function named *name*."""
    pending = caller.properties.setdefault(_PENDING, [])
    item = (name, qualified)
    if item not in pending:
        pending.append(item)


def _family(path: str, cache: dict[str, str | None]) -> str | None:
    suffix = Path(path).suffix
    if suffix not in cache:
        from trailhead.services.indexing.adapters.registry import get_adapter

        adapter = get_adapter(Path(path))
        cache[suffix] = None if adapter is None else adapter.call_family()
    return cache[suffix]


def resolve_name_calls(graph: PropertyGraph, *, infer: bool = True) -> None:
    """Turn the recorded calls of *graph* into ``calls`` edges."""
    functions = graph.vertices("function")
    callers = [v for v in functions if _PENDING in v.properties]
    if not callers:
        return

    families: dict[str, str | None] = {}
    by_file: dict[tuple[str, str], list[Vertex]] = defaultdict(list)
    by_family: dict[tuple[str | None, str], list[Vertex]] = defaultdict(list)
    for v in functions:
        name = v.properties.get("name")
        path = v.properties.get("path")
        if not name or not path:
            continue
        by_file[(path, name)].append(v)
        by_family[(_family(path, families), name)].append(v)

    for caller in callers:
        pending = caller.properties.pop(_PENDING)
        path = caller.properties.get("path", "")
        family = _family(path, families)
        caller_is_test = is_test_path(path)
        # One edge for each callee, "exact" if any of the calls to it is:
        # the order of the calls does not change what is stored.
        linked: dict[str, tuple[Vertex, str]] = {}

        def link(callee: Vertex, resolution: str) -> None:
            if callee.id == caller.id:
                return
            if callee.id not in linked or resolution == "exact":
                linked[callee.id] = (callee, resolution)

        for name, qualified in pending:
            # The caller counts as a function of its file: a recursive call
            # stays in the file (link() drops the self edge) instead of
            # falling through to a function of that name in another file.
            local = by_file.get((path, name), [])
            if local:
                if not qualified:
                    for callee in local:
                        link(callee, "exact" if len(local) == 1 else "inferred")
                elif len(local) == 1:
                    link(local[0], "inferred")
                continue
            if not infer or family is None:
                continue
            if qualified and name.lower() in _COMMON_METHOD_NAMES:
                continue
            candidates = [v for v in by_family.get((family, name), ())
                          if v.properties.get("path") != path]
            if len(candidates) != 1:
                continue
            (callee,) = candidates
            if not caller_is_test and is_test_path(callee.properties.get("path", "")):
                continue
            link(callee, "inferred")

        for callee, resolution in linked.values():
            graph.add_edge("calls", caller, callee, resolution=resolution)
