"""Ansible adapter for YAML playbooks and role files.

Detection is content-aware to avoid claiming every ``.yml``/``.yaml`` file:

1. Tier 0 path-shape checks (strong + weak Ansible conventions)
2. Tier 1 lexical sniff over first ~100 lines
3. Tier 2 structural YAML parse fallback

The parser emits existing graph labels so current query templates work:

* ``module`` for each Ansible file
* ``function`` for plays/tasks/handlers
* ``defines`` edges from module->play and play->task/handler, or module->task
* ``imports`` edges from playbook/role files to imported modules and roles
* ``calls`` edges from notifying tasks to same-scope handlers
"""
from __future__ import annotations

import io
from functools import lru_cache
import logging
import re
from pathlib import Path
from typing import Any

from trailhead.services.indexing.adapters.base import LanguageAdapter
from trailhead.services.indexing.graph import PropertyGraph, Vertex

logger = logging.getLogger(__name__)

_STRONG_ROLE_DIRS = {"tasks", "handlers", "defaults", "vars", "meta"}
_WEAK_HINT_DIRS = {"group_vars", "host_vars", "tasks", "handlers"}

_TIER1_REJECT_RE = re.compile(r"^(apiVersion|services|jobs|openapi|swagger)\s*:")
_TIER1_PLAY_KEYS_RE = re.compile(r"^\s{0,4}(hosts|tasks|roles|import_playbook)\s*:")
_TIER1_TASK_KEYS_RE = re.compile(
    r"^\s{0,4}((?:[A-Za-z_][\w]*\.)*(include_tasks|import_tasks|include_role)|block|notify)\s*:"
)
_DEFERRED_IMPORTS_KEY = "_ansible_import_playbook_targets"
_DEFERRED_ROLE_IMPORTS_KEY = "_ansible_role_import_targets"
_DEFERRED_MODULE_IMPORTS_KEY = "_ansible_module_import_targets"
_DEFERRED_NOTIFY_KEY = "_ansible_notify_targets"
_TASK_IMPORT_KEYS = ("include_tasks", "import_tasks", "include_vars")

_TASK_CONTROL_KEYS = {
    "name",
    "vars",
    "when",
    "tags",
    "register",
    "become",
    "become_user",
    "become_method",
    "delegate_to",
    "run_once",
    "loop",
    "with_items",
    "with_dict",
    "with_list",
    "with_fileglob",
    "environment",
    "ignore_errors",
    "changed_when",
    "failed_when",
    "check_mode",
    "retries",
    "delay",
    "until",
    "notify",
}


class AnsibleAdapter(LanguageAdapter):
    """Language adapter for Ansible-shaped YAML files."""

    extensions = frozenset({".yml", ".yaml"})

    @classmethod
    def is_available(cls) -> bool:
        try:
            import ruamel.yaml  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def matches(cls, path: Path) -> bool:
        strong_path = _is_strong_ansible_path(path)
        weak_path = _is_weak_ansible_path(path)

        if strong_path:
            return True

        if not path.exists():
            return weak_path

        sniff = _tier1_lexical_decision(path)
        if sniff is not None:
            return sniff

        if _tier2_structural_decision(path):
            return True

        return weak_path and _looks_like_vars_file(path)

    def parse(self, path: Path, graph: PropertyGraph) -> Vertex:
        yaml = _yaml_loader(round_trip=True)
        text = path.read_text(encoding="utf-8")
        data = yaml.load(text)

        module_name, module_kind = _module_identity(path)
        module_props: dict[str, Any] = {
            "name": module_name,
            "path": str(path),
            "kind": module_kind,
        }

        role_description = _role_docstring(path, data)
        if role_description:
            module_props["docstring"] = role_description

        module_v = graph.add_vertex("module", **module_props)

        import_targets = _collect_import_playbook_targets(data)
        if import_targets:
            module_v.properties[_DEFERRED_IMPORTS_KEY] = import_targets

        role_targets = _collect_role_targets(data)
        if role_targets:
            module_v.properties[_DEFERRED_ROLE_IMPORTS_KEY] = role_targets

        if isinstance(data, list):
            if import_targets or any(_is_play_mapping(item) for item in data if isinstance(item, dict)):
                self._parse_playbook_list(path, data, graph, module_v)
            else:
                item_kind = "handler" if _is_handler_file(path) else "task"
                self._parse_task_list(path, data, graph, module_v, module_v, item_kind=item_kind)

        return module_v

    def finalize(self, graph: PropertyGraph) -> None:
        modules_by_path: dict[str, Vertex] = {}
        for vertex in graph.vertices("module"):
            path_value = vertex.properties.get("path")
            if isinstance(path_value, str) and path_value:
                modules_by_path[path_value] = vertex

        externals_by_name: dict[str, Vertex] = {}
        for vertex in graph.vertices("external"):
            name_value = vertex.properties.get("name")
            if isinstance(name_value, str) and name_value:
                externals_by_name[name_value] = vertex

        seen_import_pairs = {
            (edge.out_v.id, edge.in_v.id)
            for edge in graph.edges("imports")
        }
        seen_call_pairs = {
            (edge.out_v.id, edge.in_v.id)
            for edge in graph.edges("calls")
        }

        module_name_by_path: dict[str, str] = {}
        handler_vertices_by_scope: dict[str, dict[str, Vertex]] = {}
        for module_v in graph.vertices("module"):
            path_value = module_v.properties.get("path")
            module_name = module_v.properties.get("name")
            if isinstance(path_value, str) and path_value and isinstance(module_name, str) and module_name:
                module_name_by_path[path_value] = module_name

        for handler_v in graph.vertices("function"):
            if handler_v.properties.get("kind") != "handler":
                continue
            handler_path = handler_v.properties.get("path")
            handler_name = handler_v.properties.get("name")
            if not isinstance(handler_path, str) or not handler_path:
                continue
            if not isinstance(handler_name, str) or not handler_name:
                continue
            scope_name = module_name_by_path.get(handler_path)
            if not scope_name:
                continue
            handler_vertices_by_scope.setdefault(scope_name, {})[handler_name] = handler_v

        for module_v in graph.vertices("module"):
            self._resolve_module_imports(
                graph,
                module_v,
                modules_by_path,
                externals_by_name,
                seen_import_pairs,
                deferred_key=_DEFERRED_IMPORTS_KEY,
            )
            self._resolve_module_imports(
                graph,
                module_v,
                modules_by_path,
                externals_by_name,
                seen_import_pairs,
                deferred_key=_DEFERRED_MODULE_IMPORTS_KEY,
            )
            self._resolve_role_imports(
                graph,
                module_v,
                modules_by_path,
                externals_by_name,
                seen_import_pairs,
                deferred_key=_DEFERRED_ROLE_IMPORTS_KEY,
            )

        for task_v in graph.vertices("function"):
            self._resolve_task_notifications(
                graph,
                task_v,
                module_name_by_path,
                handler_vertices_by_scope,
                seen_call_pairs,
            )

    def _resolve_module_imports(
        self,
        graph: PropertyGraph,
        module_v: Vertex,
        modules_by_path: dict[str, Vertex],
        externals_by_name: dict[str, Vertex],
        seen_import_pairs: set[tuple[str, str]],
        *,
        deferred_key: str,
    ) -> None:
        path_value = module_v.properties.get("path")
        if not isinstance(path_value, str) or not path_value:
            return

        raw_targets = module_v.properties.pop(deferred_key, None)
        if not isinstance(raw_targets, list):
            return

        source_path = Path(path_value)
        for raw_target in raw_targets:
            if not isinstance(raw_target, str):
                continue

            target = raw_target.strip()
            if not target:
                continue
            if "{{" in target:
                target_v = _get_or_create_external_vertex(graph, externals_by_name, target)
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)
                continue

            resolved = _resolve_relative_module_target(source_path, target)
            target_v = _find_module_vertex_for_path(modules_by_path, resolved)
            if target_v is not None:
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)
            else:
                target_v = _get_or_create_external_vertex(graph, externals_by_name, target)
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)

    def _resolve_role_imports(
        self,
        graph: PropertyGraph,
        module_v: Vertex,
        modules_by_path: dict[str, Vertex],
        externals_by_name: dict[str, Vertex],
        seen_import_pairs: set[tuple[str, str]],
        *,
        deferred_key: str,
    ) -> None:
        path_value = module_v.properties.get("path")
        if not isinstance(path_value, str) or not path_value:
            return

        raw_targets = module_v.properties.pop(deferred_key, None)
        if not isinstance(raw_targets, list):
            return

        source_path = Path(path_value)
        for raw_target in raw_targets:
            if not isinstance(raw_target, str):
                continue

            target = raw_target.strip()
            if not target:
                continue
            if "{{" in target:
                target_v = _get_or_create_external_vertex(graph, externals_by_name, target)
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)
                continue

            resolved = _resolve_role_module_target(source_path, target)
            target_v = _find_module_vertex_for_path(modules_by_path, resolved)
            if target_v is not None:
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)
            else:
                target_v = _get_or_create_external_vertex(graph, externals_by_name, target)
                _add_import_edge_once(graph, module_v, target_v, seen_import_pairs)

    def _resolve_task_notifications(
        self,
        graph: PropertyGraph,
        task_v: Vertex,
        module_name_by_path: dict[str, str],
        handler_vertices_by_scope: dict[str, dict[str, Vertex]],
        seen_call_pairs: set[tuple[str, str]],
    ) -> None:
        path_value = task_v.properties.get("path")
        if not isinstance(path_value, str) or not path_value:
            return

        raw_targets = task_v.properties.pop(_DEFERRED_NOTIFY_KEY, None)
        if not isinstance(raw_targets, list):
            return

        scope_name = module_name_by_path.get(path_value)
        if not scope_name:
            return

        scoped_handlers = handler_vertices_by_scope.get(scope_name, {})
        for raw_target in raw_targets:
            if not isinstance(raw_target, str):
                continue

            target = raw_target.strip()
            if not target:
                continue

            handler_v = scoped_handlers.get(target)
            if handler_v is not None:
                _add_call_edge_once(graph, task_v, handler_v, seen_call_pairs)

    def _parse_playbook_list(
        self,
        path: Path,
        plays: list[Any],
        graph: PropertyGraph,
        module_v: Vertex,
    ) -> None:
        for play in plays:
            if not isinstance(play, dict) or not _is_play_mapping(play):
                continue

            line = _node_line(play)
            play_name = str(play.get("name") or play.get("hosts") or f"play ({path.name}:{line})")
            play_v = graph.add_vertex(
                "function",
                name=play_name,
                path=str(path),
                line=line,
                kind="play",
                source=_dump_snippet(play),
            )
            graph.add_edge("defines", module_v, play_v)

            role_targets = _play_role_targets(play)
            if role_targets:
                module_v.properties.setdefault(_DEFERRED_ROLE_IMPORTS_KEY, []).extend(role_targets)

            self._parse_task_list(
                path,
                play.get("tasks"),
                graph,
                play_v,
                module_v,
                item_kind="task",
            )
            self._parse_task_list(
                path,
                play.get("handlers"),
                graph,
                play_v,
                module_v,
                item_kind="handler",
            )

    def _parse_task_list(
        self,
        path: Path,
        task_items: Any,
        graph: PropertyGraph,
        owner_v: Vertex,
        module_v: Vertex,
        *,
        item_kind: str,
    ) -> None:
        if not isinstance(task_items, list):
            return

        for item in task_items:
            if not isinstance(item, dict):
                continue

            import_target = _task_import_target(item)
            if import_target:
                module_v.properties.setdefault(_DEFERRED_MODULE_IMPORTS_KEY, []).append(import_target)

            line = _node_line(item)
            module_name = _task_module_name(item)
            task_name = str(item.get("name") or f"{module_name} ({path.name}:{line})")

            props: dict[str, Any] = {
                "name": task_name,
                "path": str(path),
                "line": line,
                "kind": item_kind,
                "source": _dump_snippet(item),
            }
            if module_name:
                props["module_name"] = module_name

            task_v = graph.add_vertex("function", **props)
            graph.add_edge("defines", owner_v, task_v)

            notify_targets = _task_notify_targets(item)
            if notify_targets:
                task_v.properties[_DEFERRED_NOTIFY_KEY] = notify_targets

            role_targets = _task_role_targets(item)
            if role_targets:
                module_v.properties.setdefault(_DEFERRED_ROLE_IMPORTS_KEY, []).extend(role_targets)


def _module_identity(path: Path) -> tuple[str, str]:
    role_name = _role_name(path)
    if role_name:
        return role_name, "role"
    return path.stem, "playbook"


def _collect_import_playbook_targets(data: Any) -> list[str]:
    if not isinstance(data, list):
        return []

    targets: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        value = item.get("import_playbook")
        if isinstance(value, str) and value.strip():
            targets.append(value.strip())
    return targets


def _collect_role_targets(data: Any) -> list[str]:
    if not isinstance(data, list):
        return []

    targets: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        targets.extend(_play_role_targets(item))
    return targets


def _play_role_targets(play_mapping: dict[str, Any]) -> list[str]:
    return _normalize_target_values(play_mapping.get("roles"))


def _task_role_targets(task_mapping: dict[str, Any]) -> list[str]:
    for raw_key, value in task_mapping.items():
        key = str(raw_key)
        if key.rsplit(".", 1)[-1] != "include_role":
            continue

        normalized = _normalize_target_values(value)
        if normalized:
            return normalized

    return []


def _task_notify_targets(task_mapping: dict[str, Any]) -> list[str]:
    return _normalize_target_values(task_mapping.get("notify"))


def _normalize_target_values(value: Any) -> list[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []

    if isinstance(value, list):
        targets: list[str] = []
        for item in value:
            targets.extend(_normalize_target_values(item))
        return targets

    if isinstance(value, dict):
        targets: list[str] = []
        for key in ("name", "role"):
            targets.extend(_normalize_target_values(value.get(key)))
        return targets

    return []


def _task_import_target(task_mapping: dict[str, Any]) -> str | None:
    for raw_key, value in task_mapping.items():
        key = str(raw_key)
        if not _is_task_import_key(key):
            continue
        if isinstance(value, str) and value.strip():
            return value.strip()

        if isinstance(value, dict):
            file_value = value.get("file")
            if isinstance(file_value, str) and file_value.strip():
                return file_value.strip()

    return None


def _is_task_import_key(key: str) -> bool:
    return key.rsplit(".", 1)[-1] in _TASK_IMPORT_KEYS


def _resolve_relative_module_target(source_path: Path, target: str) -> Path:
    target_path = Path(target)
    if target_path.is_absolute():
        return target_path.resolve()

    candidate = (source_path.parent / target_path).resolve()
    return _normalize_yaml_candidate(candidate)


def _resolve_role_module_target(source_path: Path, target: str) -> Path:
    target_path = Path(target)
    if target_path.is_absolute():
        return target_path.resolve()

    root = _source_root_for_role_resolution(source_path)
    return (root / "roles" / target_path / "tasks" / "main.yml").resolve()


def _source_root_for_role_resolution(source_path: Path) -> Path:
    parts = list(source_path.parts)
    lowered = [part.lower() for part in parts]
    for idx, part in enumerate(lowered):
        if part == "roles":
            if idx == 0:
                return source_path.parent
            return Path(*parts[:idx])
    return source_path.parent


def _get_or_create_external_vertex(
    graph: PropertyGraph,
    externals_by_name: dict[str, Vertex],
    name: str,
) -> Vertex:
    existing = externals_by_name.get(name)
    if existing is not None:
        return existing

    created = graph.add_vertex("external", name=name)
    externals_by_name[name] = created
    return created


def _add_import_edge_once(
    graph: PropertyGraph,
    source_v: Vertex,
    target_v: Vertex,
    seen_import_pairs: set[tuple[str, str]],
) -> None:
    pair = (source_v.id, target_v.id)
    if pair in seen_import_pairs:
        return

    seen_import_pairs.add(pair)
    graph.add_edge("imports", source_v, target_v)


def _add_call_edge_once(
    graph: PropertyGraph,
    source_v: Vertex,
    target_v: Vertex,
    seen_call_pairs: set[tuple[str, str]],
) -> None:
    pair = (source_v.id, target_v.id)
    if pair in seen_call_pairs:
        return

    seen_call_pairs.add(pair)
    graph.add_edge("calls", source_v, target_v)


def _normalize_yaml_candidate(candidate: Path) -> Path:
    if candidate.suffix:
        return candidate

    yml_candidate = candidate.with_suffix(".yml")
    if yml_candidate.exists():
        return yml_candidate

    yaml_candidate = candidate.with_suffix(".yaml")
    if yaml_candidate.exists():
        return yaml_candidate

    return candidate


def _find_module_vertex_for_path(modules_by_path: dict[str, Vertex], resolved: Path) -> Vertex | None:
    resolved_key = str(resolved)
    direct_match = modules_by_path.get(resolved_key)
    if direct_match is not None:
        return direct_match

    if resolved.suffix:
        return None

    for suffix in (".yml", ".yaml"):
        alternate = modules_by_path.get(str(resolved.with_suffix(suffix)))
        if alternate is not None:
            return alternate

    return None


def _role_docstring(path: Path, data: Any) -> str | None:
    if path.name not in {"main.yml", "main.yaml"}:
        return None
    if not _has_role_subdir(path, "meta"):
        return None
    if not isinstance(data, dict):
        return None
    galaxy_info = data.get("galaxy_info")
    if isinstance(galaxy_info, dict):
        description = galaxy_info.get("description")
        if isinstance(description, str) and description.strip():
            return description.strip()
    return None


def _is_handler_file(path: Path) -> bool:
    return _has_role_subdir(path, "handlers")


def _has_role_subdir(path: Path, subdir: str) -> bool:
    parts = [part.lower() for part in path.parts]
    for idx, part in enumerate(parts):
        if part == "roles" and idx + 2 < len(parts):
            if parts[idx + 2] == subdir:
                return True
    return False


def _role_name(path: Path) -> str | None:
    parts = list(path.parts)
    lowered = [part.lower() for part in parts]
    for idx, part in enumerate(lowered):
        if part == "roles" and idx + 1 < len(parts):
            return parts[idx + 1]
    return None


def _is_strong_ansible_path(path: Path) -> bool:
    parts = [part.lower() for part in path.parts]
    for idx, part in enumerate(parts):
        if part != "roles":
            continue
        if idx + 3 >= len(parts):
            continue
        if parts[idx + 2] in _STRONG_ROLE_DIRS:
            return True
    return False


def _is_weak_ansible_path(path: Path) -> bool:
    parent_names = {p.lower() for p in path.parent.parts}
    return any(name in parent_names for name in _WEAK_HINT_DIRS)


def _looks_like_vars_file(path: Path) -> bool:
    parent_names = {p.lower() for p in path.parent.parts}
    return "group_vars" in parent_names or "host_vars" in parent_names


def _tier1_lexical_decision(path: Path) -> bool | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            lines: list[str] = []
            for idx, line in enumerate(handle):
                if idx >= 100:
                    break
                lines.append(line.rstrip("\n"))
    except (OSError, UnicodeDecodeError):
        return False

    for line in lines:
        if _TIER1_REJECT_RE.match(line):
            return False

    has_top_level_sequence = any(line.startswith("- ") for line in lines)
    if has_top_level_sequence:
        if any(_TIER1_PLAY_KEYS_RE.match(line) for line in lines):
            return True
        if any(_TIER1_TASK_KEYS_RE.match(line) for line in lines):
            return True

    return None


def _tier2_structural_decision(path: Path) -> bool:
    try:
        yaml = _yaml_loader(round_trip=False)
        data = yaml.load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return False
    except Exception as exc:
        # Treat ruamel parser/constructor failures as non-matches, but avoid
        # masking dependency issues such as ImportError from _yaml_loader.
        if exc.__class__.__module__.startswith("ruamel"):
            return False
        raise

    if isinstance(data, list):
        if not data:
            return False
        first = data[0]
        if isinstance(first, dict) and _is_play_mapping(first):
            return True
        return any(isinstance(item, dict) and _is_task_like_mapping(item) for item in data)

    if isinstance(data, dict):
        if _looks_like_vars_file(path):
            return True
        return _is_play_mapping(data)

    return False


def _is_play_mapping(item: dict[str, Any]) -> bool:
    return any(key in item for key in ("hosts", "tasks", "roles"))


def _is_task_like_mapping(item: dict[str, Any]) -> bool:
    if _task_module_name(item):
        return True

    if any(key in item for key in ("block", "notify", "when")):
        return True

    for key in item.keys():
        base_key = str(key).rsplit(".", 1)[-1]
        if base_key in {"include_tasks", "import_tasks", "include_role"}:
            return True

    return False


def _task_module_name(task_mapping: dict[str, Any]) -> str:
    if "block" in task_mapping:
        return "block"
    if "include_tasks" in task_mapping:
        return "include_tasks"
    if "import_tasks" in task_mapping:
        return "import_tasks"
    if "include_role" in task_mapping:
        return "include_role"

    action = task_mapping.get("action")
    if isinstance(action, dict) and action:
        first_action_key = next(iter(action.keys()))
        return str(first_action_key)

    local_action = task_mapping.get("local_action")
    if isinstance(local_action, dict) and local_action:
        first_local_action_key = next(iter(local_action.keys()))
        return str(first_local_action_key)

    for key in task_mapping.keys():
        key_text = str(key)
        if key_text in _TASK_CONTROL_KEYS:
            continue
        if key_text.startswith("with_"):
            continue
        return key_text

    return "task"


def _node_line(node: Any) -> int:
    lc = getattr(node, "lc", None)
    line = getattr(lc, "line", None)
    if isinstance(line, int):
        return line + 1
    return 1


def _dump_snippet(node: Any) -> str:
    try:
        yaml = _snippet_yaml()
        stream = io.StringIO()
        yaml.dump(node, stream)
        return stream.getvalue().strip()
    except Exception:
        return str(node)


@lru_cache(maxsize=1)
def _snippet_yaml():
    return _yaml_loader(round_trip=True)


def _yaml_loader(*, round_trip: bool):
    from ruamel.yaml import YAML

    yaml = YAML(typ="rt" if round_trip else "safe")
    yaml.preserve_quotes = True
    return yaml
