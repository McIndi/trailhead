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
