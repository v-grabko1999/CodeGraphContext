# MCP tools reference

The current catalog is generated from `src/codegraphcontext/tool_definitions.py`
during every documentation build. It includes every registered tool, required
argument, type, default, enum and nested schema for the source package version.

- [MCP workflows and result interpretation](docs/reference/mcp.md)
- [Online generated input schemas](https://codegraphcontext.github.io/reference/mcp-catalog/)
- [Runtime source registry](../src/codegraphcontext/tool_definitions.py)

For the installed server, call MCP `tools/list`. Disabled tools and older
installed packages can differ from the current source documentation. To build
locally, install `mkdocs` and `mkdocs-material`, then run `mkdocs build --clean`
from `docs/`. The pre-build hook regenerates the schema catalog automatically.

## Managed project graphs

For a local POSIX client using a dedicated remote FalkorDB graph, launch
`cgc mcp start` in the project with `CGC_MCP_SYNC_ROOT` set to its absolute
path and `FALKORDB_GRAPH_NAME` set to a unique graph for that project.
Stop existing watchers for this graph first. Leave the variable unset
for ordinary unmanaged sessions. An administrator can also bind existing
launchers through `~/.codegraphcontext/mcp-sync.json`.

```json
{
  "host": "127.0.0.1",
  "port": 6390,
  "roots": {"cgc_example": "/home/user/progs/example"}
}
```

The server synchronizes before graph queries, including
`list_indexed_repositories`. Managed sessions expose two additional tools
that take an empty argument object.

| Tool | Result |
| --- | --- |
| `get_index_status` | Reports `current` or `stale` without writing the graph. Counts are null when no comparable index exists. |
| `sync_code_graph` | Waits for a verified refresh and reports the applied updates and final status. |

A refresh replaces changed files together, then resolves relationships
against the whole repository. A missing or interrupted index, changed
indexer or project configuration, and large batches can require a full
rebuild. Allow enough time for the first query. On `sync_failed`, inspect
the reported cause before retrying. The requested query has not been served.

Clients sharing the same local configuration directory serialize reads
and writes for the same graph. Other hosts and direct database clients
do not participate in these locks. Use one managed root per graph and
open a separate session for another project. Background indexing,
watching, context switching, import and deletion tools are unavailable
in this mode.
