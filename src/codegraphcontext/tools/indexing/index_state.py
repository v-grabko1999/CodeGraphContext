"""Whether the graph of a repository is still that of the files on disk.

A finished index leaves the hash of each file on its `File` node, and on the `Repository` node one hash over all that
the graph depends on: the files, the project files that name packages or describe a build, the settings, and the
installed code. The latter is emptied before anything is written or deleted, so a run that was interrupted, or an
update of a single file, never looks complete.

`indexed_by` on the `Repository` names only the code and the settings that all its nodes were written with. An index
into an empty graph sets it when it begins, and an update of a single file leaves it: a watcher that starts can still
tell a graph of another version from its own. While an index runs, `index_state` names the process, so one that was
interrupted differs from one that is under way.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field
from hashlib import blake2b
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set
from uuid import uuid4

from ...cli.config_manager import get_config_value
from .parse_cache import CODE
from .persistence.utils import execute_read_operation, execute_write_operation, get_backend_type
from .persistence.writer import _normalize_path, _normalize_prefix
from .resolution.project_config import project_config_facts

_SETTINGS = (
    "INDEX_SOURCE", "REDACT_SECRETS", "SCIP_INDEXER", "SCIP_LANGUAGES", "SKIP_EXTERNAL_RESOLUTION",
    "ENABLE_INHERIT_RESOLVE", "ENABLE_VECTOR_RESOLVE",
)
_CONFIG_FILES = ("go.mod", "package.json", "tsconfig.json", "jsconfig.json", "wails.json")
_ROWS = 5000
UNFINISHED = "unfinished "
FAILED = UNFINISHED + "and failed"
_RUNS: Set[str] = set()  # those of this process


def new_run() -> str:
    """The `index_state` of a repository while this process writes or deletes its graph."""
    run = f"{UNFINISHED}{uuid4().hex} {platform.node() or '?'} {os.getpid()}"
    _RUNS.add(run)
    return run


def end_run(run: str) -> None:
    """The run is over. What still has it for its `index_state` was not written or deleted to the end."""
    _RUNS.discard(run)


def was_interrupted(state: Optional[str]) -> bool:
    """Whether *state* is that of a run whose process is gone. False also if that cannot be told: another machine may
    have written it."""
    if state == FAILED:
        return True
    parts = (state or "").removeprefix(UNFINISHED).rsplit(" ", 2)
    if not (state or "").startswith(UNFINISHED) or len(parts) != 3 or parts[1] != (platform.node() or "?"):
        return False
    if parts[2] == str(os.getpid()):
        return state not in _RUNS  # the number was given out again, as after the restart of a container
    if os.name != "posix" or not parts[2].isdigit():
        return False
    try:
        os.kill(int(parts[2]), 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


@dataclass
class Changes:
    """What differs from the last index. False if nothing does."""

    changed: List[str] = field(default_factory=list)
    added: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)
    other: bool = False

    def __bool__(self) -> bool:
        return self.other or bool(self.changed or self.added or self.deleted)

    def __str__(self) -> str:
        counts = [(self.changed, "changed"), (self.added, "added"), (self.deleted, "deleted")]
        files = ", ".join(f"{len(paths)} {what}" for paths, what in counts if paths)
        return f"files: {files}" if files else "the settings, the project files, or the version of CodeGraphContext"


def _hash(content: bytes) -> str:
    return blake2b(content, digest_size=16).hexdigest()


def _file_hash(path: Path) -> str:
    try:
        return _hash(path.read_bytes())
    except OSError:
        return "unreadable"


def _installed() -> Any:
    """What tells one build from another."""
    if CODE is not None:
        return CODE
    binary = os.stat(sys.executable)
    return binary.st_size, binary.st_mtime_ns


def _settings() -> List[Any]:
    return [get_config_value(name) for name in _SETTINGS] + [os.environ.get("CGC_EMBEDDING_MODEL")]


def writer_of_index() -> str:
    """Names the installed code and the settings, which an index would be written with now."""
    return _hash(repr((_installed(), _settings())).encode("utf-8", "surrogateescape"))


def _project_files(root: Path) -> List[Path]:
    """Files besides the source that an index reads: builds, MyBatis mappers, and, as a directory of a repository can be
    indexed alone, the configuration above it."""
    found = [path for name in ("build.gradle*", "settings.gradle*", "pom.xml") for path in sorted(root.rglob(name))]
    for path in sorted(root.rglob("*.xml")):
        try:
            if path.is_file() and b"<mapper" in path.read_bytes():
                found.append(path)
        except OSError:
            continue
    found += [directory / name for directory in root.resolve().parents for name in _CONFIG_FILES]
    return sorted({path for path in found if path.is_file()})


def _scip(root: Path) -> Any:
    if (get_config_value("SCIP_INDEXER") or "false").lower() != "true":
        return None
    from ..scip_indexer import EXTENSION_TO_SCIP, ScipIndexer, is_scip_available

    database = ScipIndexer._find_compdb(root)
    languages = sorted({entry[0] for entry in EXTENSION_TO_SCIP.values()})
    return [is_scip_available(language) for language in languages], _file_hash(Path(database)) if database else None


class IndexState:
    """The state of the *files* of a repository as they are now."""

    def __init__(self, root: Path, files: Iterable[Path]) -> None:
        self.root = _normalize_path(root)
        self.prefix = _normalize_prefix(root)
        files = list(files)
        self.files: Dict[str, str] = {_normalize_path(file): _file_hash(Path(file)) for file in files}
        facts = project_config_facts(root.resolve(), files)
        self.whole = _hash(
            repr(
                (_installed(), _settings(), _scip(root), sorted(facts.items()),
                 [(str(path), _file_hash(path)) for path in _project_files(root)], sorted(self.files.items()))
            ).encode("utf-8", "surrogateescape")
        )

    def changes(self, driver: Any) -> Optional[Changes]:
        """What changed since the graph was written, None if that is not known."""

        def read(session):
            whole = session.run("MATCH (r:Repository {path: $path}) RETURN r.index_state AS state", path=self.root).data()
            if not whole or not whole[0]["state"] or whole[0]["state"].startswith(UNFINISHED):
                return None, []
            if whole[0]["state"] == self.whole:
                return self.whole, []
            query = "MATCH (r:Repository) WHERE r.path STARTS WITH $prefix RETURN r.path AS path"
            inner = [row["path"].rstrip("/") + "/" for row in session.run(query, prefix=self.prefix).data()]
            query = "MATCH (f:File) WHERE f.path STARTS WITH $prefix RETURN f.path AS path, f.content_hash AS hash"
            files = session.run(query, prefix=self.prefix).data()
            # one inside of it that its index does not cover is not a part of it
            apart = tuple(path for path in inner if not any(file.startswith(path) for file in self.files))
            return whole[0]["state"], [row for row in files if not row["path"].startswith(apart)]

        whole, rows = execute_read_operation(driver, get_backend_type(driver), read)
        if whole is None:
            return None
        if whole == self.whole:
            return Changes()
        before = {row["path"]: row["hash"] for row in rows if row["hash"]}
        return Changes(
            sorted(path for path, value in self.files.items() if before.get(path, value) != value),
            sorted(self.files.keys() - before.keys()),
            sorted(before.keys() - self.files.keys()),
            other=True,
        )

    def record(self, driver: Any, run: str) -> None:
        """The full index *run* is complete. Nothing happens if another run or a change began after it."""
        rows = [{"path": path, "hash": value} for path, value in sorted(self.files.items())]

        def write(session):
            for start in range(0, len(rows), _ROWS):
                session.run(
                    "UNWIND $batch AS row MATCH (f:File {path: row.path}) SET f.content_hash = row.hash",
                    batch=rows[start:start + _ROWS],
                )
            session.run(
                "MATCH (r:Repository {path: $path}) WHERE r.index_state = $run SET r.index_state = $state",
                path=self.root, run=run, state=self.whole,
            )

        execute_write_operation(driver, get_backend_type(driver), write)
