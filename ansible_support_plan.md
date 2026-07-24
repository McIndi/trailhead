# Ansible support for trailhead — implementation handoff

## Scope decision (read first)

We are **not** adding generic YAML support. A `docker-compose.yml` or `openapi.yaml`
yields a `module` vertex and nothing else — all of the index-bloat cost, none of the
navigational value. We are adding **Ansible** support: playbooks, roles, tasks,
handlers, and the include/import/notify edges between them.

Because Ansible is a *convention layered on YAML*, not a file extension, the adapter
must not claim every `.yml`/`.yaml` file. That constraint drives Phase 1.

Assumption: Ansible content is indexed into the **same** database alongside code. If
that changes (separate index per tree), Phase 1 can be dropped and the adapter can
register for `.yml`/`.yaml` unconditionally.

## Progress update (2026-07-24)

### Completed execution slice: Phase 1 (content-aware adapter dispatch)

- Added `LanguageAdapter.matches(path)` hook with a permissive default in
  `adapters/base.py`.
- Changed adapter registry to keep multiple adapters per extension and select
  the first candidate whose `matches(path)` returns True.
- Added `has_adapter(path)` as the authoritative gate and exported it from
  `adapters/__init__.py`.
- Updated all four suffix-only gates to use `has_adapter` as the final decider:
  - `discovery.should_index_path`
  - `live_indexer._include_watch_change`
  - `live_indexer.LiveIndexer.reindex_paths` (via `should_index_path`)
  - `sqlite_store.reindex_file`
- Added Phase 1 tests in `src/tests/test_indexing.py` covering:
  - exclusive match selection
  - tie-break by registration order
  - instance-method `matches()` compatibility in adapter dispatch
  - `has_adapter == False` when all candidates decline
  - ignored-file short-circuit before matcher execution
  - unclaimed paths never reaching `parse_file`
- Added explicit Phase 1 deletion-path coverage in `src/tests/test_live_indexer.py`:
  - adapter matcher that only accepts missing paths still allows `reindex_paths`
    to evict deleted files from `indexed_files`

### Completed execution slice: Phase 2 core (Ansible adapter + packaging + focused tests)

- Added new optional `AnsibleAdapter` in `src/trailhead/services/indexing/adapters/ansible.py`
  with Tier 0/1/2 detection:
  - Tier 0 strong/weak path-shape heuristics
  - Tier 1 first-100-lines lexical reject/accept rules
  - Tier 2 structural YAML fallback using `ruamel.yaml`
- Implemented core parsing for Ansible-shaped YAML files into existing graph labels:
  - `module` vertices with `kind="playbook"|"role"`
  - `function` vertices with `kind="play"|"task"|"handler"`
  - `defines` edges for module→play and play/module→task/handler
  - task fallback naming and `module_name` extraction for unnamed tasks
- Wired adapter registration and packaging:
  - Added `AnsibleAdapter` to optional adapter auto-registration in
    `adapters/__init__.py`
  - Added `ansible = ["ruamel.yaml>=0.18"]` extra and included it in
    `all-languages` in `pyproject.toml`
- Added `src/tests/test_ansible_adapter.py` covering:
  - strong missing-path match behavior
  - weak-path vs Tier 1 reject precedence
  - positive playbook matching
  - malformed YAML and non-UTF-8 negative cases
  - parse output for play/task/handler and role task-file module kind
- Validation run:
  - `pytest -q src/tests/test_ansible_adapter.py` → 7 passed
  - `pytest -q src/tests/test_indexing.py -k TestAdapterDispatch` → 6 passed

### Completed execution slice: Phase 2 hardening (Tier-1 regression + dependency-signal fix)

- Fixed matcher control flow in `adapters/ansible.py` so Tier 1 accept is final:
  - changed `matches()` from "Tier 1 accept -> run Tier 2 parse" to
    `if sniff is not None: return sniff`
  - this restores the intended fast path and prevents valid playbooks from being
    downgraded to False by unrelated Tier 2 failures
- Fixed over-broad exception handling in `_tier2_structural_decision`:
  - removed blanket `except ... Exception` that masked dependency failures
  - now returns False for I/O/encoding issues and ruamel parse errors only
  - non-ruamel exceptions (including missing dependency import paths) now surface
    instead of being silently misclassified as "not Ansible"
- Expanded `src/tests/test_ansible_adapter.py` with missing regression coverage:
  - oversized (~12k-task) playbook accepted via Tier 1 without calling Tier 2
  - Tier 2 reachability when first 100 lines are a long comment banner
  - dependency-missing signal test: Tier 2 path raises `ImportError`
  - end-to-end `index_directory` excludes docker-compose, GitHub Actions, and k8s YAML fixtures
  - unavailable-adapter gating keeps `.yml`/`.yaml` out of `supported_suffixes()`
- Validation run:
  - `pytest -q src/tests/test_ansible_adapter.py` → 12 passed

### Completed execution slice: Phase 3a (post-pass finalize hook + `import_playbook` edges)

- Added `LanguageAdapter.finalize(graph)` default no-op hook in
  `adapters/base.py` for optional graph-wide post-processing.
- Added `finalize_graph(graph)` in `adapters/registry.py` and exported it from
  `adapters/__init__.py`.
- Updated `walker.index_directory` to run `finalize_graph(graph)` after file
  parse iteration, enabling cross-file resolution after all module vertices
  exist.
- Implemented deferred `import_playbook` edge resolution in
  `adapters/ansible.py`:
  - parse phase captures top-level `import_playbook` targets on the module vertex
  - finalize phase resolves targets relative to the source playbook and emits
    `imports` edges module→module when resolvable
  - unresolved/Jinja targets emit `external` vertices via `_add_external`
- Added Phase 3a integration coverage in `src/tests/test_ansible_adapter.py`:
  - `index_directory` resolves `import_playbook` to a concrete module edge even
    when target file is parsed later in alphabetical order
  - Jinja templated `import_playbook` target degrades to an `external` import
- Validation run:
  - `pytest -q src/tests/test_ansible_adapter.py` → 14 passed
  - `pytest -q src/tests/test_indexing.py -k TestAdapterDispatch` → 6 passed

### Completed execution slice: Phase 3b reliability and CI hardening

- Fixed incremental/full persistence mismatch for adapter scratch properties:
  - added private-key filtering (`_`-prefixed keys) in sqlite persistence paths
    so internal staging fields (including `_ansible_import_playbook_targets`) are
    never written to `vertices.properties_json`
  - applied to both full graph persist and incremental slice upsert for
    consistent rows regardless of indexing mode
- Fixed `import_playbook` phantom symbol emission in `AnsibleAdapter`:
  - `import_playbook` no longer qualifies as a play mapping
  - list documents with only import directives now route through playbook logic
    for edge extraction without producing synthetic `kind="play"` vertices
- Hardened live indexing worker loop:
  - `_worker_loop` now catches/logs per-batch exceptions and continues instead
    of terminating the worker thread on first malformed input
- Closed CI dependency gap:
  - added `ruamel.yaml>=0.18` to the `dev` extra used by
    `.github/workflows/publish.yml` test job (`pip install -e ".[dev]"`)
- Added regression coverage:
  - incremental `reindex_file` strips internal properties before persistence
  - worker loop continues processing after a failed batch
  - `- import_playbook: ...` parse path emits imports edges without creating
    play vertices
  - malformed-Ansible-shaped input test captures the failure mode that used to
    terminate watch-mode worker execution without the new guard
- Validation runs:
  - `pytest -q src/tests/test_ansible_adapter.py src/tests/test_live_indexer.py` → 25 passed
  - `pytest -q` → 136 passed

### Completed execution slice: Phase 3c include/import task-module edges

- Extended deferred cross-file resolution in `adapters/ansible.py` to handle
  task-level module imports:
  - captures `include_tasks`, `import_tasks`, and `include_vars` targets during
    parse and stages them on module vertices
  - resolves staged targets in `finalize()` to `imports` edges from the
    including module to the target module
  - supports string targets and mapping-form task includes using `file:`
  - keeps Jinja path expressions (`{{ ... }}`) as explicit `external` imports
- Refactored finalize target resolution to reuse one module-path index and one
  shared resolver path for deferred target keys. This addresses the known future
  hot spot where additional deferred collections (`roles`, `notify`) would
  otherwise repeat per-key full scans.
- Expanded Phase 3 integration coverage in `src/tests/test_ansible_adapter.py`:
  - include/import task directives resolve to concrete module `imports` edges
  - Jinja include target degrades to `external` without crashes

### Completed execution slice: Phase 3c follow-up (FQCN keys + dedup)

- Fixed include/import directive key matching for collection-qualified forms:
  - `ansible.builtin.include_tasks` and `ansible.builtin.import_tasks` now
    resolve exactly like short forms
  - matching is based on the final directive segment so collection aliases are
    handled consistently
- Added finalize-level deduplication for `imports` edges across all deferred
  import sources, so repeated includes/imports do not inflate edge counts:
  - duplicate module->module imports now collapse to a single edge
  - duplicate module->external imports also collapse to a single edge
- Collapsed identical relative-path import resolvers into one shared helper,
  reducing duplicated logic ahead of upcoming Phase 3 role-resolution work.
- Expanded integration coverage in `src/tests/test_ansible_adapter.py`:
  - FQCN include/import directives produce concrete module imports edges
  - repeated include/import of the same target yields one imports edge

### Completed execution slice: Phase 3d (role imports + notify-to-handler calls)

- Extended deferred cross-file resolution in `adapters/ansible.py` to cover the
  remaining Ansible-specific relationships:
  - play `roles:` entries and `include_role` tasks now resolve to role module
    `imports` edges
  - `notify:` targets now resolve to `calls` edges against handler vertices in
    the same Ansible scope
- Added regression coverage in `src/tests/test_ansible_adapter.py`:
  - playbook `roles:` and `include_role` both resolve to role module imports
  - notifying a handler inside a role produces a `calls` edge to that handler
- Validation run:
  - `pytest -q src/tests/test_ansible_adapter.py` → 22 passed

### Status

- Phase 1 implementation: complete.
- Phase 2 core (adapter + packaging + focused tests): complete.
- Phase 2 hardening (regression and dependency-signal fixes): complete.
- Phase 3 (cross-file edges): complete.
- Phase 4 (README/docs + broader fixture matrix + optional-adapter absence tests): complete.

---

## Phase 1 — Content-aware adapter dispatch

**Goal:** let an adapter decline a file whose extension it nominally handles.
This phase is independently correct, ships no behavior change, and can merge alone.

### 1a. `adapters/base.py` — add an opt-in hook to `LanguageAdapter`

```python
    @classmethod
    def matches(cls, path: Path) -> bool:
        """Return True if this adapter should handle *path*.

        Called only after the extension already matched.  Adapters that own their
        extension outright (the default) accept every candidate.  Adapters sharing
        a generic extension (e.g. Ansible vs. any other YAML) override this to
        inspect the path and, if needed, the file contents.

        Must tolerate a non-existent *path*: deleted files are re-checked here so
        they can be evicted from the index, and content inspection is impossible
        at that point.  Decide on path shape alone when the file is gone.
        """
        return True
```

### 1b. `adapters/registry.py` — allow multiple adapters per extension

`_registry` becomes `dict[str, list[LanguageAdapter]]`.

- `register(adapter)` appends rather than overwrites.
- `get_adapter(path)` returns the **first candidate in registration order** whose
  `matches(path)` is True, else `None`.
- **Tie rule:** when more than one adapter returns True, first-registered wins. This is
  the whole rule — do not add explicit priority numbers. No tie is reachable today
  (Ansible is the only adapter claiming `.yml`/`.yaml`); the rule exists so third-party
  adapters registered later cannot silently displace a built-in.
- `supported_suffixes()` unchanged — still returns the key set. It stays a **cheap
  prefilter only**; it is no longer the authoritative gate.
- Add the new authoritative gate:

```python
def has_adapter(path: Path) -> bool:
    """Return True if some registered adapter will actually parse *path*."""
    return get_adapter(path) is not None
```

Export `has_adapter` from `adapters/__init__.py` (`__all__` + import list).

### 1c. Replace every suffix-only gate with `has_adapter`

There are exactly four, and **all four must change together** or files will be
discovered and then fail to parse:

Line numbers are as of this writing and will drift — the function names are the
authoritative targets.

| File | Function | Line (approx.) | Current | Change to |
|---|---|---|---|---|
| `discovery.py` | `should_index_path` | 53 / 62-63 | `if path.suffix not in suffixes` is the *only* gate | keep it as a cheap prefilter, then add `has_adapter(path)` as the decider — see body below |
| `live_indexer.py` | `_include_watch_change` | 202-203 | `Path(path).suffix in supported_suffixes()` | `has_adapter(Path(path))` |
| `live_indexer.py` | `LiveIndexer.reindex_paths` | 145-152 | passes `suffixes=` to `should_index_path` | keep the call; see note |
| `sqlite_store.py` | `reindex_file` | 334 | `resolved_path.suffix in supported_suffixes()` | `has_adapter(resolved_path)` |

Note on `should_index_path(..., suffixes=...)`: keep the parameter for signature
compatibility (tests pass it), but use it only as the cheap prefilter before calling
`has_adapter`. Suggested body:

```python
    suffixes = suffixes or supported_suffixes()
    if path.suffix not in suffixes:      # cheap reject, no I/O
        return False
    if is_ignored_path(path, root, spec=spec):
        return False
    return has_adapter(path)             # may read file contents
```

Order matters: ignore-check *before* `has_adapter`, so ignored files never get
sniffed. This is what keeps `discover_source_files`'s `rglob("*")` from opening
every YAML file in `node_modules`.

### 1d. Deletion path — the subtle one

`LiveIndexer.reindex_paths` gates **deleted** paths through
`should_index_path` before calling `reindex_file`, which is what evicts them from the
index. A deleted file cannot be content-sniffed. If `AnsibleAdapter.matches()` returns
False for a missing file, **deleted playbooks are never removed from the index.**

`matches()` must therefore decide on path shape alone when `path.exists()` is False.
Since the Ansible path heuristics below are purely lexical, this falls out naturally.
Phase 1 now includes an explicit deletion-path regression test at the indexing layer.

### Phase 1 tests

- **Exclusive match:** two adapters registered for the same extension, only one
  returning True — that one wins. Assert for both registration orders, so the test
  pins "the matcher decides", not "position decides".
- **Tie:** two adapters for the same extension, *both* returning True — the
  first-registered wins. Assert both orders; this is the rule from 1b and it is
  otherwise untested.
- `has_adapter` is False when every candidate declines.
- `should_index_path` returns False for an ignored file **without** reading it
  (assert via a `matches()` that raises if called).
- A path that no adapter claims never reaches `parse_file`.

---

## Phase 2 — `adapters/ansible.py`

### Parser: `ruamel.yaml`, not `tree-sitter-yaml`

Do **not** add a `tree-sitter-yaml` extra. Every other adapter uses tree-sitter because
it needs syntax→semantics for a real grammar; here we need the *data* (task names,
module keys, `include_tasks`, `notify`). tree-sitter yields `block_mapping_pair` nodes
that would have to be reassembled into dicts by hand — more code, worse result.

`ruamel.yaml` in round-trip mode gives the dict **and** `node.lc.line` (0-based) per
mapping, so line numbers for the graph are preserved.

```toml
ansible = ["ruamel.yaml>=0.18"]
```

Add to `[project.optional-dependencies]` in `pyproject.toml` and to the
`all-languages` list. `is_available()` returns False when `ruamel.yaml` is absent,
matching the existing optional-adapter pattern in `adapters/__init__.py`.

### Detection — `matches()`

Three tiers, evaluated in order. Stop at the first one that decides.

**Tier 0 — path shape (lexical, no I/O).** Two strengths, and the difference matters:

- **Strong (accept outright, skip Tiers 1-2):** the fully anchored role layout,
  `<...>/roles/<name>/{tasks,handlers,defaults,vars,meta}/*.yml`. This shape is
  unambiguous; nothing else uses it.
- **Weak (mark as candidate, *continue* to Tier 1):** the file merely sits under a
  directory named `group_vars/`, `host_vars/`, `tasks/`, or `handlers/`. A bare
  `tasks/` directory is not exclusive to Ansible, so this must not bypass the Tier 1
  negative signals.

Splitting these two is the point. If weak path hits accepted outright, a
`tasks/deploy.yml` holding a docker-compose or GitHub Actions document would be
accepted with its `services:`/`jobs:` marker never examined — the loosest rule in the
scheme would silently outrank the most reliable rejections.

This tier is the *only* one that runs when `path.exists()` is False, which is what
makes the deletion path in 1d work. **When the file is gone, both strengths accept.**
That is deliberate: a false accept on a deleted path is free. `reindex_file` responds
by deleting vertex rows and an `indexed_files` row that were never there — a no-op.
A false *reject* is what costs you, because the entry then never leaves the index.

Keep the whole tier purely lexical — no `stat` beyond the existence check, no reads.

**Tier 1 — lexical content sniff (no YAML parse).** Read the first ~100 lines and
match anchored regexes against them:

- *Reject* on a column-0 key of `apiVersion:` (Kubernetes, paired with `kind:`),
  `services:` (docker-compose), `jobs:` (GitHub Actions, paired with `on:`),
  `openapi:` / `swagger:`.
- *Accept* on a column-0 `- ` (top-level sequence) combined with a `hosts:`,
  `tasks:`, `roles:`, or `import_playbook:` key at indent ≤ 4; or on a column-0 `- `
  combined with any of `include_tasks:`, `import_tasks:`, `include_role:`, `block:`,
  `notify:`.

Both signal sets are heuristics, and the rejects are deliberately narrow — they name
four specific non-Ansible formats rather than trying to describe "not Ansible". Resist
the urge to grow them into a general classifier; Tier 2 is the correct place for
anything this tier cannot decide cheaply. A weak Tier 0 candidate that trips a reject
here is rejected, which is the intended precedence.

The 100-line window means a file opening with a long comment banner or a license
header can push its markers out of reach. That is by design, not a gap: such a file
abstains here and Tier 2 settles it correctly. The window is a fast path, not a
decision boundary.

**Do not YAML-parse a truncated buffer.** The earlier draft of this plan said to cap
sniffing at ~8KB and check parsed structure; those are incompatible, because a
document sliced at a byte offset is not valid YAML and will fail to load. Tier 1
sidesteps it entirely: it is regex over text, so truncation is harmless.

File size is also not a correctness variable here. Every Ansible discriminator lives
in the first few *top-level* keys — a 5,000-line playbook still declares `- hosts:` at
the top. Document depth does not push these markers past the window.

**Tier 2 — full parse (rare).** Only when Tiers 0 and 1 both abstain. Load the whole
document and apply the structural checks: top level is a *sequence* whose first mapping
contains `hosts`, or any of `tasks`/`roles`/`import_playbook`; or a sequence of mappings
where an item pairs `name` with a task-ish key (`block`, `include_tasks`,
`import_tasks`, `include_role`, `when`, `notify`).

The cost is acceptable because `parse()` full-parses the file anyway — worst case is
2x on the small subset that reaches this tier. If that ever shows up in profiles,
memoize by `(path, mtime_ns)`; do not optimize preemptively.

Guard Tiers 1 and 2 with try/except: a malformed or non-UTF-8 file must return False,
never raise. `walker.index_directory` catches parse failures, but `should_index_path`
runs during discovery where an exception would abort the whole walk.

### Vertex model — reuse existing labels

**Every template in `query_templates.py` that surfaces a symbol** filters on
`v.label = 'function'` or `v.label IN ('module', 'function')` — 11 of the 14. The other
three (`dependency_hotspots`, `external_dependency_pressure`, `orphan_edges`) are
edge- and health-diagnostics that filter on edge labels instead.

So new vertex labels would be indexed and then visible *only* in orphan-edge
diagnostics — absent from all 11 symbol queries and from the query UI. Follow the
`html.py` precedent (it maps id'd elements onto `function`):

| Ansible concept | label | properties |
|---|---|---|
| playbook file / `roles/<name>` | `module` | `name`, `path`, `kind="playbook"\|"role"`, `docstring` |
| play within a playbook | `function` | `name` (from `name:`, else `hosts:` value), `path`, `line`, `kind="play"`, `source` |
| task / block | `function` | `name`, `path`, `line`, `kind="task"`, `source`, `module_name` (the Ansible module invoked, e.g. `ansible.builtin.copy`) |
| handler | `function` | same as task, `kind="handler"` |
| unresolvable target | `external` | `name` — reuse `_add_external` from `base.py` |

The `kind` property carries the Ansible-specific type without breaking existing
queries. Do **not** invent `play`/`task`/`role` labels in this phase.

- `source`: the re-serialized YAML snippet for the task. This feeds embeddings and the
  `todo_fixme_inventory` / `largest_untested_symbols` templates.
- `complexity`: omit it. `_complexity` is McCabe over tree-sitter branching nodes and
  has no meaningful analogue here. Omitting leaves it NULL, which the
  `function_complexity` template sorts last — correct behavior.
- `docstring`: for a role, the `galaxy_info.description` from `meta/main.yml` if present.
- Unnamed tasks: fall back to `f"{module_name} ({path.name}:{line})"`. Never emit an
  empty `name` — `_collect_calls_ts`-style name resolution and the duplicate-name
  template both assume non-empty.

### Edges

| Edge | From → To | Source |
|---|---|---|
| `defines` | module → function | playbook→play, play→task, role→task/handler |
| `imports` | module → module/external | `import_playbook` |

Phase 2 emits `defines` only. Cross-file resolution is Phase 3.

---

## Phase 3 — Cross-file edges

This is the part that makes the feature worth more than grep. Once you have dicts it
is straightforward; budget well under a day.

Resolve against vertices already in the `PropertyGraph`:

- `include_tasks` / `import_tasks` / `include_vars`: value is a path relative to the
  including file's directory (and, for roles, to `roles/<name>/tasks/`). Resolve to a
  `module` vertex → `imports` edge.
- `roles:` list and `include_role: name:`: resolve `<playbook_dir>/roles/<name>/tasks/main.yml`.
  Emit `imports` playbook → role module.
- `import_playbook`: relative path → `module`, `imports` edge.
- `notify: <handler name>`: resolve against `function` vertices with `kind="handler"`
  in the same role → `calls` edge (task → handler). This reuses the `calls` label so
  `most_called_functions` and `call_graph_hubs` templates light up for free.

**Ordering problem:** `walker.index_directory` parses files one at a time into a
shared graph, so a target may not exist yet when the including file is parsed. Two
options — pick (a):

(a) Buffer unresolved references as vertex properties during `parse`, then resolve in
a post-pass. Requires a new optional `finalize(graph)` hook on `LanguageAdapter`
called once by `index_directory` after the file loop. Cleanest, and other adapters
can use it later.

(b) Resolve lazily at query time. Rejected — pushes Ansible semantics into SQL.

**Note:** `reindex_file` (incremental path) parses a *single* file into a fresh graph,
so cross-file edges cannot be recomputed there. Accept this for now: incremental
reindex of an Ansible file will drop its outbound cross-file edges until the next full
build. Document it; do not try to fix it in this pass.

### Known-unresolvable, handle explicitly

- **Jinja2 in paths** — `{{ role_path }}/x.yml`, `{{ item }}`. Detect `{{` in the value
  and emit an `external` vertex named with the raw template string. Do not attempt
  evaluation.
- **`with_items` / `loop` over include targets** — same treatment.
- **Variable precedence** — out of scope entirely. No vars edges in this pass.

---

## Phase 4 — Tests, docs, packaging

### Tests (`src/tests/test_ansible_adapter.py`, new file)

Fixtures: a small tree under `tmp_path` with `site.yml`, `roles/web/tasks/main.yml`,
`roles/web/handlers/main.yml`, `roles/web/meta/main.yml`, plus **negative fixtures**:
`docker-compose.yml`, `.github/workflows/ci.yml`, a k8s manifest.

Cases:
1. `matches()` True for each Ansible fixture, False for each negative fixture.
2. `matches()` on a **non-existent** path under `roles/web/tasks/` returns True
   (deletion path, Phase 1d).
3. `matches()` returns False on malformed YAML, on truncated YAML, and on a
   non-UTF-8 file — rather than raising in any of the three cases.
4. **Oversized playbook:** a `site.yml` with `- hosts:` at the top followed by
   ~10,000 lines of tasks still returns True, and does so via Tier 1 (assert no full
   parse occurred — e.g. patch the loader to raise). This is the false-negative case
   the 8KB cap would have created.
5. **Tier 2 reachability:** a playbook that Tier 0 and Tier 1 both abstain on (no
   `roles/` path, no column-0 `- ` in the first 100 lines — e.g. a 150-line license
   banner above the first task) is still correctly classified.
6. **Weak Tier 0 does not outrank Tier 1 rejects:** a docker-compose document placed
   at `tasks/deploy.yml` returns False. Its mirror — `roles/web/tasks/main.yml`
   holding real Ansible — returns True via strong Tier 0.
7. Play/task/handler vertices produced with correct `kind`, `name`, `line`.
8. Unnamed task gets the synthesized fallback name, never empty.
9. `include_tasks` produces an `imports` edge to the right module vertex.
10. `notify:` produces a `calls` edge to the handler.
11. Jinja2 include target produces an `external` vertex, no crash.
12. `index_directory` over the fixture tree does **not** index the negative fixtures.
13. Adapter absent (`ruamel.yaml` not importable) → `is_available()` False and
    `.yml` stays out of `supported_suffixes()`.

Also extend `test_indexing.py` with the Phase 1 dispatch tests listed above.

### Docs

- `README.md` language table: add an Ansible row. State plainly that it matches
  Ansible-shaped YAML only, and list the Tier 0/1/2 detection rules — a user whose
  unconventionally-laid-out playbook is skipped needs to be able to see why, and to
  know that moving it under `roles/` or `tasks/` makes Tier 0 accept it.
- `README.md` custom-adapter section: document the new `matches()` hook.
- Note the incremental-reindex edge-drop caveat from Phase 3.

### Packaging

- `pyproject.toml`: `ansible = ["ruamel.yaml>=0.18"]`, add to `all-languages`.
- `adapters/__init__.py`: import `AnsibleAdapter`, append to `_OPTIONAL_ADAPTERS`,
  add to `__all__`.

---

## Merge order

Phase 1 → Phase 2 → Phase 3 → Phase 4 docs. Phases 1 and 2 are each independently
mergeable. **Do not start Phase 2 before Phase 1 is merged** — an adapter registered
for `.yml` without content-aware dispatch will pull every YAML file in every indexed
repo into the graph and generate embeddings for all of them.

## Non-goals for this pass

Vars/defaults precedence modeling, `ansible.cfg` parsing, inventory files (INI form),
collections/`requirements.yml`, Jinja2 evaluation, Molecule scenarios, and
`ansible-lint` rule integration.