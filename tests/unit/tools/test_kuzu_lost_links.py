"""KuzuDB 0.11 drops links of other repositories when the last ones of a table are deleted: the user has to hear of it."""

from unittest.mock import MagicMock, patch

import pytest

from codegraphcontext.tools.indexing.persistence import writer as module


@pytest.mark.parametrize("backend, left, damaged", [("kuzudb", 3, ["/code/a"]), ("kuzudb", 8, []), ("ladybugdb", 3, [])])
def test_the_repositories_that_lost_links(backend, left, damaged):
    writer = module.GraphWriter(MagicMock(), MagicMock())
    counts, asked = [8, left], []

    def run(query, **parameters):
        asked.append(query)
        if "r.indexed_by AS writer" in query:
            return [{"path": "/code/a", "writer": None}]
        result = MagicMock()
        if "MATCH (r:Repository) WHERE NOT" in query:
            result.data.return_value = [{"path": "/code/a"}]
        if "count(r) AS count" in query:
            result.single.return_value = {"count": counts.pop(0)}
        return result

    session = MagicMock(run=run)
    writer.driver.session.return_value.__enter__.return_value = session
    with (
        patch.object(module, "get_backend_type", return_value=backend),
        patch.object(module, "execute_read_operation", side_effect=lambda _driver, _backend, work: work(session)),
        patch.object(module, "execute_write_operation", side_effect=lambda _driver, _backend, work: work(session)),
    ):
        writer._find_damage("/code/b/", writer._links_of_others("/code/b/"))
    assert writer.damaged == damaged
    assert any("r.index_state = ''" in query for query in asked) == bool(damaged)
