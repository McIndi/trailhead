"""Ansible adapter for YAML playbooks and role files.

Detection is content-aware to avoid claiming every ``.yml``/``.yaml`` file:

1. Tier 0 path-shape checks (strong + weak Ansible conventions)
2. Tier 1 lexical sniff over first ~100 lines
3. Tier 2 structural YAML parse fallback

The parser emits existing graph labels so current query templates work:

* ``module`` for each Ansible file
* ``function`` for plays/tasks/handlers
* ``defines`` edges from module->play and play->task/handler, or module->task
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

from trailhead.services.indexing.adapters.base import LanguageAdapter
from trailhead.services.indexing.adapters.base import _add_external
from trailhead.services.indexing.graph import PropertyGraph, Vertex

logger = logging.getLogger(__name__)

_STRONG_ROLE_DIRS = {"tasks", "handlers", "defaults", "vars", "meta"}
_WEAK_HINT_DIRS = {"group_vars", "host_vars", "tasks", "handlers"}

_TIER1_REJECT_RE = re.compile(r"^(apiVersion|services|jobs|openapi|swagger)\s*:")
_TIER1_PLAY_KEYS_RE = re.compile(r"^\s{0,4}(hosts|tasks|roles|import_playbook)\s*:")
_TIER1_TASK_KEYS_RE = re.compile(r"^\s{0,4}(include_tasks|import_tasks|include_role|block|notify)\s*:")
_DEFERRED_IMPORTS_KEY = "_ansible_import_playbook_targets"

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

        if isinstance(data, list):
            if import_targets or any(_is_play_mapping(item) for item in data if isinstance(item, dict)):
                self._parse_playbook_list(path, data, graph, module_v)
            else:
                item_kind = "handler" if _is_handler_file(path) else "task"
                self._parse_task_list(path, data, graph, module_v, item_kind=item_kind)

        return module_v

    def finalize(self, graph: PropertyGraph) -> None:
        modules_by_path: dict[str, Vertex] = {}
        for vertex in graph.vertices("module"):
            path_value = vertex.properties.get("path")
            if isinstance(path_value, str) and path_value:
                modules_by_path[path_value] = vertex

        for module_v in graph.vertices("module"):
            path_value = module_v.properties.get("path")
            if not isinstance(path_value, str) or not path_value:
                continue

            raw_targets = module_v.properties.pop(_DEFERRED_IMPORTS_KEY, None)
            if not isinstance(raw_targets, list):
                continue

            source_path = Path(path_value)
            for raw_target in raw_targets:
                if not isinstance(raw_target, str):
                    continue
                target = raw_target.strip()
                if not target:
                    continue
                if "{{" in target:
                    _add_external(target, module_v, graph)
                    continue

                resolved = _resolve_import_playbook_target(source_path, target)
                target_v = modules_by_path.get(str(resolved))
                if target_v is not None:
                    graph.add_edge("imports", module_v, target_v)
                else:
                    _add_external(target, module_v, graph)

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

            self._parse_task_list(path, play.get("tasks"), graph, play_v, item_kind="task")
            self._parse_task_list(path, play.get("handlers"), graph, play_v, item_kind="handler")

    def _parse_task_list(
        self,
        path: Path,
        task_items: Any,
        graph: PropertyGraph,
        owner_v: Vertex,
        *,
        item_kind: str,
    ) -> None:
        if not isinstance(task_items, list):
            return

        for item in task_items:
            if not isinstance(item, dict):
                continue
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


def _resolve_import_playbook_target(source_path: Path, target: str) -> Path:
    target_path = Path(target)
    if target_path.is_absolute():
        return target_path.resolve()

    candidate = (source_path.parent / target_path).resolve()
    if candidate.suffix:
        return candidate

    yaml_candidate = candidate.with_suffix(".yml")
    if yaml_candidate.exists():
        return yaml_candidate

    return candidate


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
    return any(key in item for key in ("block", "include_tasks", "import_tasks", "include_role", "notify", "when"))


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
        yaml = _yaml_loader(round_trip=True)
        stream = io.StringIO()
        yaml.dump(node, stream)
        return stream.getvalue().strip()
    except Exception:
        return str(node)


def _yaml_loader(*, round_trip: bool):
    from ruamel.yaml import YAML

    yaml = YAML(typ="rt" if round_trip else "safe")
    yaml.preserve_quotes = True
    return yaml
