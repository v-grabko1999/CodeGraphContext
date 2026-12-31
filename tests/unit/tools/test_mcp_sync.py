"""Managed MCP reads must either see a verified project or fail closed."""
import asyncio
import json
import os
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from codegraphcontext.cli import config_manager
from codegraphcontext.server import MCPServer
from codegraphcontext.tools.indexing import mcp_sync
from codegraphcontext.tools.indexing.index_state import Changes, IndexState

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Managed sync uses POSIX locks")


@pytest.fixture
def managed(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(mcp_sync, "CONFIG_DIR", tmp_path)
    monkeypatch.delenv("CGC_MCP_SYNC_ROOT", raising=False)
    server = MCPServer.__new__(MCPServer)
    server.cwd = project
    server._context_note_pending = False
    server._context_lock = threading.RLock()
    server.db_manager = SimpleNamespace(
        graph_name="demo", host="127.0.0.1", port=1234, get_backend_type=lambda: "falkordb-remote",
    )
    server.graph_builder = Mock()
    server.code_finder = Mock()
    server.resolved_context = SimpleNamespace(cgcignore_path=None)
    server.find_code_tool = Mock(return_value={"success": True})
    server._managed = mcp_sync.ManagedGraph(server, project, "demo")
    server._init_tools()
    return server


def test_binding_requires_explicit_opt_in_and_matching_endpoint(managed, tmp_path):
    assert mcp_sync.binding(managed) is None
    config = tmp_path / "mcp-sync.json"
    config.write_text(json.dumps({"host": "127.0.0.1", "port": 1234, "roots": {"demo": str(managed.cwd)}}))
    assert mcp_sync.binding(managed).root == managed.cwd
    managed.db_manager.port += 1
    assert mcp_sync.binding(managed) is None


def test_managed_catalog_and_arguments(managed):
    assert "get_index_status" in managed.tools and "sync_code_graph" in managed.tools
    assert not (mcp_sync.UNMANAGED_ONLY & managed.tools.keys())
    managed._managed.ensure = Mock()
    for tool, args in [
        ("watch_directory", {"path": str(managed.cwd)}),
        ("sync_code_graph", {"repo_path": "/unexpected"}),
        ("find_code", {"graph_name": "other", "query": "demo"}),
    ]:
        assert "error" in asyncio.run(managed.handle_tool_call(tool, args))
    managed._managed.ensure.assert_not_called()
    managed._managed = None
    managed._init_tools()
    assert "sync_code_graph" not in managed.tools and "watch_directory" in managed.tools


def test_failure_never_serves_a_stale_answer(managed):
    managed._managed.ensure = Mock(side_effect=RuntimeError("simulated interrupted index"))
    result = asyncio.run(managed.handle_tool_call("find_code", {"query": "abc"}))
    assert result["error_type"] == "sync_failed"
    managed.find_code_tool.assert_not_called()


def test_status_is_read_only_and_batch_is_verified_before_query(managed):
    graph = managed._managed
    state = SimpleNamespace(files={})
    pending = Changes(added=["new.go"], changed=["old.go"], deleted=["removed.go"])
    graph._inspect = Mock(side_effect=[
        (state, pending, True), (state, pending, True),
        (state, Changes(changed=["concurrent.go"]), True), (state, Changes(), True),
    ])
    events = []
    graph._incremental = Mock(side_effect=lambda _, diff: events.append(diff.changed[0]))
    managed.find_code_tool.side_effect = lambda **_: events.append("query") or {"success": True}
    status = asyncio.run(managed.handle_tool_call("get_index_status", {}))
    assert status["status"] == "stale" and not events
    assert asyncio.run(managed.handle_tool_call("find_code", {"query": "abc"}))["success"]
    assert events == ["old.go", "concurrent.go", "query"]


def test_dynamic_discovery_and_same_size_edits_invalidate_the_fast_path(managed, monkeypatch):
    graph = managed._managed
    folder = managed.cwd / "empty"
    folder.mkdir()
    f = managed.cwd / "module.go"
    f.write_text("package before")
    state = IndexState(managed.cwd, [f])
    stamps = mcp_sync._inputs(managed.cwd, state, None)
    graph._last = state, stamps
    monkeypatch.setattr(mcp_sync, "read_state", lambda *_: state.whole)
    assert not graph._inspect()[1]
    before = f.stat()
    f.write_text("package after_")
    os.utime(f, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert mcp_sync._stamp(f) != stamps[str(f)]
    (folder / "new.go").write_text("package test")
    assert mcp_sync._stamp(folder) != stamps[str(folder)]
    graph.server.code_finder.list_indexed_repositories.return_value = [{"path": "/different"}]
    with pytest.raises(RuntimeError, match="dedicated graph"):
        graph._inspect()


def test_non_file_inputs_require_rebuild_even_when_code_also_changes(managed):
    root = managed.cwd
    f = root / "entry.go"
    f.write_text("package first")
    old = IndexState(root, [f])
    f.write_text("package second")
    assert IndexState(root, [f])._digest(old.files) == old.whole
    (root / "go.mod").write_text("module example.org/new\n")
    assert IndexState(root, [f])._digest(old.files) != old.whole
    assert managed._managed._full(Changes(changed=[str(f)], other=True))
    assert managed._managed._full(None)


def test_snapshot_is_scoped_to_one_operation_and_its_workers(monkeypatch):
    settings = Mock(side_effect=[{"INDEX_SOURCE": "yes"}, {"INDEX_SOURCE": "no"}])
    monkeypatch.setattr(config_manager, "load_config", settings)
    with config_manager.index_config_snapshot():
        assert asyncio.run(asyncio.to_thread(config_manager.get_config_value, "INDEX_SOURCE")) == "yes"
        assert config_manager.get_config_value("INDEX_SOURCE") == "yes"
    assert config_manager.get_config_value("INDEX_SOURCE") == "no"
