from __future__ import annotations

import importlib

import pytest


class TestAnsibleAdapterMatches:
    def test_matches_strong_role_path_when_file_is_missing(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        missing = tmp_path / "roles" / "web" / "tasks" / "main.yml"
        assert AnsibleAdapter.matches(missing) is True

    def test_weak_path_does_not_outrank_tier1_reject(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        candidate = tmp_path / "tasks" / "deploy.yml"
        candidate.parent.mkdir(parents=True)
        candidate.write_text("services:\n  web:\n    image: nginx\n")

        assert AnsibleAdapter.matches(candidate) is False

    def test_matches_typical_playbook(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        playbook.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - name: Echo\n"
            "      ansible.builtin.debug:\n"
            "        msg: hello\n"
        )

        assert AnsibleAdapter.matches(playbook) is True

    def test_matches_returns_false_for_malformed_yaml(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        playbook.write_text("broken: [\n")

        assert AnsibleAdapter.matches(playbook) is False

    def test_matches_returns_false_for_non_utf8(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        playbook.write_bytes(b"\xff\xfe\x00\x01")

        assert AnsibleAdapter.matches(playbook) is False

    def test_matches_returns_false_for_truncated_yaml(self, tmp_path):
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        banner = "".join(f"# banner {index}\n" for index in range(150))
        playbook.write_text(
            banner
            + "items: [\n"
        )

        assert AnsibleAdapter.matches(playbook) is False

    def test_oversized_playbook_accepted_via_tier1_without_structural_parse(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters import ansible as ansible_mod
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        body = "".join(
            f"    - name: task {index}\n"
            "      ansible.builtin.debug:\n"
            f"        msg: line {index}\n"
            for index in range(1, 12001)
        )
        playbook.write_text("- hosts: all\n  tasks:\n" + body)

        def fail_if_called(path):
            raise AssertionError("Tier 2 parse should not run for Tier 1 accepts")

        monkeypatch.setattr(ansible_mod, "_tier2_structural_decision", fail_if_called)

        assert AnsibleAdapter.matches(playbook) is True

    def test_tier2_reachable_after_long_comment_banner(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters import ansible as ansible_mod
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        playbook = tmp_path / "site.yml"
        banner = "".join(f"# banner {index}\n" for index in range(150))
        playbook.write_text(
            banner
            + "- hosts: all\n"
            + "  tasks:\n"
            + "    - name: Echo\n"
            + "      ansible.builtin.debug:\n"
            + "        msg: hello\n"
        )

        calls = {"count": 0}
        real_tier2 = ansible_mod._tier2_structural_decision

        def counting_tier2(path):
            calls["count"] += 1
            return real_tier2(path)

        monkeypatch.setattr(ansible_mod, "_tier2_structural_decision", counting_tier2)

        assert AnsibleAdapter.matches(playbook) is True
        assert calls["count"] == 1

    def test_matches_raises_importerror_when_dependency_missing_for_tier2(self, monkeypatch, tmp_path):
        from trailhead.services.indexing.adapters import ansible as ansible_mod
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter

        candidate = tmp_path / "candidate.yml"
        candidate.write_text("# no Tier 1 marker\n")

        monkeypatch.setattr(
            ansible_mod,
            "_yaml_loader",
            lambda round_trip: (_ for _ in ()).throw(ImportError("ruamel missing")),
        )

        with pytest.raises(ImportError):
            AnsibleAdapter.matches(candidate)


class TestAnsibleAdapterParse:
    def test_parse_playbook_adds_play_task_and_handler_vertices(self, tmp_path):
        pytest.importorskip("ruamel.yaml")
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.graph import PropertyGraph

        playbook = tmp_path / "site.yml"
        playbook.write_text(
            "- name: Deploy\n"
            "  hosts: all\n"
            "  tasks:\n"
            "    - ansible.builtin.copy:\n"
            "        src: a\n"
            "        dest: b\n"
            "  handlers:\n"
            "    - name: Restart service\n"
            "      ansible.builtin.service:\n"
            "        name: nginx\n"
            "        state: restarted\n"
        )

        graph = PropertyGraph()
        module_v = AnsibleAdapter().parse(playbook, graph)

        assert module_v.label == "module"
        assert module_v.properties["kind"] == "playbook"

        functions = graph.vertices("function")
        kinds = {vertex.properties.get("kind") for vertex in functions}
        assert "play" in kinds
        assert "task" in kinds
        assert "handler" in kinds

        unnamed_task = next(
            vertex
            for vertex in functions
            if vertex.properties.get("kind") == "task"
        )
        assert unnamed_task.properties["name"]
        assert unnamed_task.properties["module_name"] == "ansible.builtin.copy"

    def test_parse_role_task_file_sets_role_module_kind(self, tmp_path):
        pytest.importorskip("ruamel.yaml")
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.graph import PropertyGraph

        task_file = tmp_path / "roles" / "web" / "tasks" / "main.yml"
        task_file.parent.mkdir(parents=True)
        task_file.write_text(
            "- name: Configure\n"
            "  ansible.builtin.template:\n"
            "    src: nginx.conf.j2\n"
            "    dest: /etc/nginx/nginx.conf\n"
        )

        graph = PropertyGraph()
        module_v = AnsibleAdapter().parse(task_file, graph)

        assert module_v.properties["kind"] == "role"
        assert module_v.properties["name"] == "web"
        tasks = [v for v in graph.vertices("function") if v.properties.get("kind") == "task"]
        assert len(tasks) == 1

    def test_parse_import_playbook_directive_does_not_emit_play_vertex(self, tmp_path):
        pytest.importorskip("ruamel.yaml")
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.graph import PropertyGraph

        playbook = tmp_path / "site.yml"
        playbook.write_text("- import_playbook: other.yml\n")

        graph = PropertyGraph()
        module_v = AnsibleAdapter().parse(playbook, graph)
        AnsibleAdapter().finalize(graph)

        plays = [
            vertex
            for vertex in graph.vertices("function")
            if vertex.properties.get("kind") == "play"
        ]
        imports = graph.out_edges(module_v, "imports")

        assert plays == []
        assert len(imports) == 1
        assert imports[0].in_v.label == "external"

    def test_malformed_ansible_shaped_input_matches_but_parse_raises(self, tmp_path):
        pytest.importorskip("ruamel.yaml")
        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.graph import PropertyGraph

        playbook = tmp_path / "site.yml"
        playbook.write_text(
            "- hosts: all\n"
            "  tasks: [\n"
        )

        assert AnsibleAdapter.matches(playbook) is True

        with pytest.raises(Exception):
            AnsibleAdapter().parse(playbook, PropertyGraph())


class TestAnsibleAdapterIntegration:
    def test_index_directory_excludes_negative_yaml_fixtures(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()

        # Positive fixture
        (root / "site.yml").write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - name: Echo\n"
            "      ansible.builtin.debug:\n"
            "        msg: hello\n"
        )

        # Negative fixtures
        (root / "docker-compose.yml").write_text("services:\n  web:\n    image: nginx\n")
        gh_dir = root / ".github" / "workflows"
        gh_dir.mkdir(parents=True)
        (gh_dir / "ci.yml").write_text("on: [push]\njobs:\n  build:\n    runs-on: ubuntu-latest\n")
        (root / "k8s.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: demo\n")

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_paths = {v.properties.get("path") for v in graph.vertices("module")}
        assert str((root / "site.yml").resolve()) in module_paths
        assert str((root / "docker-compose.yml").resolve()) not in module_paths
        assert str((gh_dir / "ci.yml").resolve()) not in module_paths
        assert str((root / "k8s.yaml").resolve()) not in module_paths

    def test_unavailable_adapter_keeps_yaml_suffixes_unregistered(self, monkeypatch):
        from trailhead.services.indexing import adapters as adapters_pkg
        from trailhead.services.indexing.adapters import ansible as ansible_mod

        monkeypatch.setattr(
            ansible_mod.AnsibleAdapter,
            "is_available",
            classmethod(lambda cls: False),
        )
        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})

        importlib.reload(adapters_pkg)
        try:
            assert ".yml" not in adapters_pkg.supported_suffixes()
            assert ".yaml" not in adapters_pkg.supported_suffixes()
        finally:
            monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
            importlib.reload(adapters_pkg)

    def test_index_directory_resolves_import_playbook_to_module_edge(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "a-main.yml"
        child = root / "z-child.yml"

        main.write_text("- import_playbook: z-child.yml\n")
        child.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - name: Echo\n"
            "      ansible.builtin.debug:\n"
            "        msg: hi\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_by_path = {
            v.properties.get("path"): v
            for v in graph.vertices("module")
            if v.properties.get("path")
        }
        main_v = module_by_path[str(main.resolve())]
        child_v = module_by_path[str(child.resolve())]

        imports = graph.out_edges(main_v, "imports")
        assert any(edge.in_v.id == child_v.id for edge in imports)

    def test_index_directory_import_playbook_jinja_target_becomes_external(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        target_expr = "{{ playbook_dir }}/child.yml"
        main.write_text(f"- import_playbook: '{target_expr}'\n")

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_v = next(v for v in graph.vertices("module") if v.properties.get("path") == str(main.resolve()))

        imports = graph.out_edges(module_v, "imports")
        external_targets = [edge.in_v for edge in imports if edge.in_v.label == "external"]
        assert any(v.properties.get("name") == target_expr for v in external_targets)

    def test_index_directory_resolves_include_and_import_tasks_to_module_edges(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        include_dir = root / "tasks"
        include_dir.mkdir()
        include_plain = include_dir / "plain.yml"
        include_dict = include_dir / "dict.yml"

        main.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - include_tasks: tasks/plain\n"
            "    - import_tasks:\n"
            "        file: tasks/dict.yml\n"
        )
        include_plain.write_text(
            "- name: Plain include task\n"
            "  ansible.builtin.debug:\n"
            "    msg: plain\n"
        )
        include_dict.write_text(
            "- name: Dict include task\n"
            "  ansible.builtin.debug:\n"
            "    msg: dict\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_by_path = {
            v.properties.get("path"): v
            for v in graph.vertices("module")
            if v.properties.get("path")
        }
        main_v = module_by_path[str(main.resolve())]
        include_plain_v = module_by_path[str(include_plain.resolve())]
        include_dict_v = module_by_path[str(include_dict.resolve())]

        imports = graph.out_edges(main_v, "imports")
        imported_ids = {edge.in_v.id for edge in imports}
        assert include_plain_v.id in imported_ids
        assert include_dict_v.id in imported_ids

    def test_index_directory_include_tasks_jinja_target_becomes_external(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        target_expr = "{{ role_path }}/tasks/runtime.yml"
        main.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            f"    - include_tasks: '{target_expr}'\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_v = next(v for v in graph.vertices("module") if v.properties.get("path") == str(main.resolve()))

        imports = graph.out_edges(module_v, "imports")
        external_targets = [edge.in_v for edge in imports if edge.in_v.label == "external"]
        assert any(v.properties.get("name") == target_expr for v in external_targets)

    def test_index_directory_resolves_fqcn_include_and_import_tasks_to_module_edges(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        include_dir = root / "tasks"
        include_dir.mkdir()
        include_a = include_dir / "a.yml"
        include_b = include_dir / "b.yml"

        main.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - ansible.builtin.include_tasks: tasks/a\n"
            "    - ansible.builtin.import_tasks:\n"
            "        file: tasks/b.yml\n"
        )
        include_a.write_text(
            "- name: Include A\n"
            "  ansible.builtin.debug:\n"
            "    msg: a\n"
        )
        include_b.write_text(
            "- name: Include B\n"
            "  ansible.builtin.debug:\n"
            "    msg: b\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_by_path = {
            v.properties.get("path"): v
            for v in graph.vertices("module")
            if v.properties.get("path")
        }
        main_v = module_by_path[str(main.resolve())]
        include_a_v = module_by_path[str(include_a.resolve())]
        include_b_v = module_by_path[str(include_b.resolve())]

        imports = graph.out_edges(main_v, "imports")
        imported_ids = {edge.in_v.id for edge in imports}
        assert include_a_v.id in imported_ids
        assert include_b_v.id in imported_ids

    def test_index_directory_deduplicates_repeated_include_import_edges(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        include_dir = root / "tasks"
        include_dir.mkdir()
        common = include_dir / "common.yml"

        main.write_text(
            "- hosts: all\n"
            "  tasks:\n"
            "    - include_tasks: tasks/common\n"
            "- hosts: web\n"
            "  tasks:\n"
            "    - import_tasks: tasks/common.yml\n"
            "    - ansible.builtin.include_tasks:\n"
            "        file: tasks/common.yml\n"
        )
        common.write_text(
            "- name: Common\n"
            "  ansible.builtin.debug:\n"
            "    msg: common\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_by_path = {
            v.properties.get("path"): v
            for v in graph.vertices("module")
            if v.properties.get("path")
        }
        main_v = module_by_path[str(main.resolve())]
        common_v = module_by_path[str(common.resolve())]

        imports = graph.out_edges(main_v, "imports")
        common_edges = [edge for edge in imports if edge.in_v.id == common_v.id]
        assert len(common_edges) == 1

    def test_index_directory_resolves_roles_and_include_role_to_module_edges(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        main = root / "site.yml"
        web_task = root / "roles" / "web" / "tasks" / "main.yml"
        api_task = root / "roles" / "api" / "tasks" / "main.yml"

        web_task.parent.mkdir(parents=True)
        api_task.parent.mkdir(parents=True)
        main.write_text(
            "- hosts: all\n"
            "  roles:\n"
            "    - web\n"
            "  tasks:\n"
            "    - include_role:\n"
            "        name: api\n"
        )
        web_task.write_text(
            "- name: Web setup\n"
            "  ansible.builtin.debug:\n"
            "    msg: web\n"
        )
        api_task.write_text(
            "- name: API setup\n"
            "  ansible.builtin.debug:\n"
            "    msg: api\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        module_by_path = {
            v.properties.get("path"): v
            for v in graph.vertices("module")
            if v.properties.get("path")
        }
        main_v = module_by_path[str(main.resolve())]
        web_v = module_by_path[str(web_task.resolve())]
        api_v = module_by_path[str(api_task.resolve())]

        imports = graph.out_edges(main_v, "imports")
        imported_ids = {edge.in_v.id for edge in imports}
        assert web_v.id in imported_ids
        assert api_v.id in imported_ids

    def test_index_directory_resolves_notify_to_handler_calls(self, monkeypatch, tmp_path):
        pytest.importorskip("ruamel.yaml")

        from trailhead.services.indexing.adapters.ansible import AnsibleAdapter
        from trailhead.services.indexing.adapters.registry import register
        from trailhead.services.indexing.walker import index_directory

        root = tmp_path / "src"
        root.mkdir()
        task_file = root / "roles" / "web" / "tasks" / "main.yml"
        handler_file = root / "roles" / "web" / "handlers" / "main.yml"

        task_file.parent.mkdir(parents=True)
        handler_file.parent.mkdir(parents=True)
        task_file.write_text(
            "- name: Update config\n"
            "  ansible.builtin.copy:\n"
            "    src: config.ini\n"
            "    dest: /etc/web/config.ini\n"
            "  notify: Restart web\n"
        )
        handler_file.write_text(
            "- name: Restart web\n"
            "  ansible.builtin.service:\n"
            "    name: web\n"
            "    state: restarted\n"
        )

        monkeypatch.setattr("trailhead.services.indexing.adapters.registry._registry", {})
        register(AnsibleAdapter())

        graph = index_directory(root)
        task_v = next(
            vertex
            for vertex in graph.vertices("function")
            if vertex.properties.get("path") == str(task_file.resolve())
            and vertex.properties.get("kind") == "task"
        )
        handler_v = next(
            vertex
            for vertex in graph.vertices("function")
            if vertex.properties.get("path") == str(handler_file.resolve())
            and vertex.properties.get("kind") == "handler"
        )

        calls = graph.out_edges(task_v, "calls")
        assert any(edge.in_v.id == handler_v.id for edge in calls)
