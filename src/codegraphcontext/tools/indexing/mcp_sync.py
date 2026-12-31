"""On-demand synchronization for a local MCP server with a dedicated FalkorDB graph.

The administrator binds a graph to a root. Tool arguments never select what
to index. The process lock covers both the freshness check and the actual
read, so another client cannot expose a partially relinked graph.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from ...cli.config_manager import CONFIG_DIR, get_config_value, index_config_snapshot
from ...utils.debug_log import error_logger
from ...utils.path_sandbox import is_path_allowed
from .index_state import Changes, end_run, new_run, read_state
from .pipeline import run_tree_sitter_index_async

# These operations could replace the managed graph, write outside the lock
# in a background job, or make the binding point at a different database.
UNMANAGED_ONLY = {
    "add_code_to_graph", "add_package_to_graph", "delete_repository", "load_bundle",
    "switch_context", "watch_directory", "unwatch_directory",
}
NO_GRAPH_READ = {
    "check_job_status", "list_jobs", "list_watched_paths", "list_graphs",
    "discover_codegraph_contexts", "search_registry_bundles",
}


def binding(server):
    """Only the local launch configuration can enable writes on read."""
    manager = server.db_manager
    graph = getattr(manager, "graph_name", None)
    root = os.environ.get("CGC_MCP_SYNC_ROOT")
    config = CONFIG_DIR / "mcp-sync.json"
    if not root and graph and config.is_file():
        settings = json.loads(config.read_text(encoding="utf-8"))
        if (manager.get_backend_type() == "falkordb-remote" and
                (manager.host, manager.port) == (settings["host"], settings["port"])):
            root = settings["roots"].get(graph)
    if not root:
        return None
    if not graph or manager.get_backend_type() != "falkordb-remote" or os.name != "posix":
        raise ValueError("Managed MCP sync requires a dedicated remote FalkorDB graph and POSIX locks")
    path = Path(root).resolve(strict=True)
    if not path.is_dir() or not (server.cwd.is_relative_to(path) or is_path_allowed(path)):
        raise ValueError("Managed graph root is outside the MCP workspace")
    return ManagedGraph(server, path, graph)


@contextmanager
def _locked(graph):
    import fcntl

    key = sha256(graph.encode()).hexdigest()
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # cgc-project takes the exclusive side while it maintains the service.
    with (CONFIG_DIR / "projects.lock").open("a") as maintenance, \
            (CONFIG_DIR / f"sync-{key}.lock").open("a") as project:
        fcntl.flock(maintenance, fcntl.LOCK_SH)
        fcntl.flock(project, fcntl.LOCK_EX)
        yield


def _stamp(path):
    try:
        stat = os.stat(path)
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    except FileNotFoundError:
        return None


def _inputs(root, state, ignore):
    # A directory stamp changes on creation, removal and atomic replacement,
    # even in a directory that had no source files at the previous scan.
    files = set(state.files) | state.inputs
    if ignore:
        files.add(str(ignore))
    for directory, dirs, names in os.walk(root):
        if ".git" in dirs:
            dirs.remove(".git")
        files.add(directory)
        for name in names:
            if name in {".cgcignore", ".gitignore", "go.mod", "foundry.toml", "remappings.txt"} or name.endswith(
                (".xml", ".gradle", ".gradle.kts", ".json")
            ):
                files.add(os.path.join(directory, name))
    for directory in root.parents:
        for name in (".cgcignore", ".gitignore", "__init__.py", "go.mod", "package.json",
                     "tsconfig.json", "jsconfig.json", "wails.json", "foundry.toml", "remappings.txt"):
            files.add(str(directory / name))
    return {path: _stamp(path) for path in files}


class ManagedGraph:
    def __init__(self, server, root, graph):
        self.server = server
        self.root = root
        self.graph = graph
        self.builder = server.graph_builder
        self.ignore = server.resolved_context.cgcignore_path
        self._last = None

    def _snapshot(self):
        if not self.root.is_dir() or self.root.resolve() != self.root:
            raise RuntimeError("The managed repository is missing or its root has changed")
        for _ in range(3):
            started = time.time_ns()
            state = self.builder._index_state(self.root, self.ignore)
            if "unreadable" in state.files.values() or any(not Path(p).is_relative_to(self.root) for p in state.files):
                raise RuntimeError("A source is unreadable or outside the managed repository")
            stamps = _inputs(self.root, state, self.ignore)
            # A concurrent edit or first-time creation of .cgcignore must
            # not pair a stale digest with a newly sampled file timestamp.
            if not any(s and s[-1] >= started for s in stamps.values()):
                return state, stamps
        raise RuntimeError("Files changed during discovery, retry the request")

    def _inspect(self):
        if self._last:
            state, stamps = self._last
            if (read_state(self.builder.driver, str(self.root)) == state.whole
                    and all(_stamp(p) == s for p, s in stamps.items())):
                return state, Changes(), False
            self._last = None

        repos = self.server.code_finder.list_indexed_repositories()
        if any(r.get("path") != str(self.root) or r.get("is_dependency") for r in repos):
            raise RuntimeError("Expected a dedicated graph containing only the managed repository")
        record = repos[0] if repos else {}
        if record.get("unfinished") == "running":
            raise RuntimeError("A separate index operation is running")
        state, stamps = self._snapshot()
        changes = state.changes(self.builder.driver) if record and not record.get("outdated") else None
        if changes is not None and not changes:
            self._last = state, stamps
        return state, changes, bool(record)

    @staticmethod
    def _full(changes):
        if changes is None or changes.other or changes.lost_links:
            return True
        paths = changes.changed + changes.added + changes.deleted
        # These languages and optional stages have additional writers or
        # depend on inputs beyond an individual file's cached syntax.
        return (len(paths) > 64
                or any(Path(p).suffix.lower() in {".java", ".kt", ".sol", ".lua", ".cpp", ".h", ".hpp", ".cc", ".cxx",
                                                ".hh", ".hxx", ".h++", ".c++", ".inl", ".ipp", ".tcc"}
                       for p in paths)
                or any(str(get_config_value(key)).lower() == "true"
                       for key in ("SCIP_INDEXER", "ENABLE_VECTOR_RESOLVE", "ENABLE_INHERIT_RESOLVE")))

    def _incremental(self, state, changes):
        builder = self.builder
        writer = builder._writer
        # Invalidate the old digest before the first write. An exception or
        # process death now forces a full repair on the next managed read.
        builder.forget_index_state(self.root)
        for path in changes.deleted + changes.changed:
            # A removed file might now be a symlink. Never follow it and
            # delete the target's symbols under the old file's identity.
            if not Path(path).is_relative_to(self.root) or Path(path).resolve() != Path(path):
                raise RuntimeError("Indexed file changed identity, a full repair is required")
            writer.delete_file_from_graph(path)
        # Adding a definition can resolve calls in an entirely unchanged
        # file. Resolve once against all parsed files, reusing ParseCache.
        with builder.driver.session() as session:
            session.run(
                "MATCH (a)-[r:CALLS|HEURISTIC_CALLS|INHERITS|IMPLEMENTS|EMBEDS|COMPANION_OF|"
                "PARTIAL_OF|PART_OF|MAPS_TO|METACLASS|DECORATED_BY|BINDS|PREVIEWS]->() "
                "WHERE a.path STARTS WITH $prefix DELETE r", prefix=state.prefix,
            )
        run = new_run()
        try:
            writer.forget_index_state(self.root, run)
            summary = {}
            asyncio.run(run_tree_sitter_index_async(
                self.root, False, None, self.ignore, writer, builder.job_manager, builder.parsers,
                builder.get_parser, builder.parse_file, builder.add_minimal_file_node,
                index_summary=summary, write_paths=set(changes.changed + changes.added),
            ))
            if summary.get("failed_files") or summary.get("unwritten_files"):
                raise RuntimeError("One or more files failed to parse or write")
            if writer.get_repo_file_paths(self.root) != set(state.files):
                raise RuntimeError("Indexed paths differ from the source snapshot")
            if not state.was_edited():
                builder.refresh_commit_hash(self.root)
                state.record(builder.driver, run)
        finally:
            end_run(run)
            writer.interrupt_run(run)

    def ensure(self, *, inspect_only=False):
        mode = "none"
        applied = []
        for attempt in range(3):
            state, changes, exists = self._inspect()
            dirty = changes is None or bool(changes)
            if not dirty or inspect_only:
                return {
                    "success": True, "repo_path": str(self.root), "status": "stale" if dirty else "current",
                    "mode": mode, "files": len(state.files), "requires_full_rebuild": dirty and self._full(changes),
                    "updates": applied,
                    **{k: len(getattr(changes, k)) if changes is not None else None
                       for k in ("changed", "added", "deleted")},
                }
            if attempt == 2:
                break
            if self._full(changes):
                mode = "full"
                if exists:
                    self.builder.delete_for_rebuild(self.root, self.ignore)
                asyncio.run(self.builder.build_graph_from_path_async(self.root, cgcignore_path=self.ignore))
                summary = self.builder.last_index_summary
                if summary.get("failed_files") or summary.get("unwritten_files"):
                    raise RuntimeError("Full index did not write every file")
            else:
                mode = "incremental"
                self._incremental(state, changes)
            applied.append({"mode": mode, **{
                key: len(getattr(changes, key)) for key in ("changed", "added", "deleted")
            }} if changes is not None else {"mode": mode})
            # Re-discover even after success: files may have been created,
            # removed or edited while the operation ran.
        raise RuntimeError("No stable index after two attempts, retry the request")

    def call(self, name, handler, args):
        if args.get("graph_name") not in (None, "", self.graph):
            return {"error": "Open MCP in the requested project to use its managed graph"}
        with self.server._context_lock, _locked(self.graph):
            try:
                with index_config_snapshot():
                    status = self.ensure(inspect_only=name == "get_index_status")
            except Exception as exc:
                self._last = None
                error_logger(f"Managed MCP sync failed: {exc}")
                return {"success": False, "error_type": "sync_failed", "error": f"Graph sync failed: {exc}"}
            if name in ("get_index_status", "sync_code_graph"):
                return status
            return handler(**args)
