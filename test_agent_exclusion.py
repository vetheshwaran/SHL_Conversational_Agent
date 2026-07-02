"""
Unit test for the refine/removal fix in app.agent.handle_recommend.

Runs with NO network access — mocks both the CatalogIndex (no embedding
model needed) and the LLM chat call (no OpenRouter key needed) so this can
be verified in any environment, including CI or a sandboxed one.

Regression this guards against (from real trace C10):
    Turn 3: "Drop the OPQ. Final list: Verify G+ and Graduate Scenarios."
    -> OPQ32r must NOT reappear in the returned shortlist, even though
       semantic search would otherwise still rank it highly for a generic
       "graduate management trainee" query.

Usage:
    python test_agent_exclusion.py
"""

from dataclasses import dataclass
from unittest.mock import patch


@dataclass
class FakeItem:
    id: str
    name: str
    url: str
    test_type: list

    def to_public_dict(self):
        return {"name": self.name, "url": self.url, "test_type": ",".join(self.test_type)}


class FakeIndex:
    """Mimics CatalogIndex.recommend()/find_by_name() with fixed, ranked results."""

    CATALOG = [
        FakeItem("verify-g-plus", "SHL Verify Interactive G+", "https://shl.com/g-plus/", ["A"]),
        FakeItem("opq32r", "Occupational Personality Questionnaire OPQ32r", "https://shl.com/opq32r/", ["P"]),
        FakeItem("grad-scenarios", "Graduate Scenarios", "https://shl.com/grad-scenarios/", ["B"]),
    ]

    def recommend(self, query, top_k=10):
        return self.CATALOG[:top_k]

    def find_by_name(self, name):
        name_l = name.lower()
        for item in self.CATALOG:
            if name_l in item.name.lower() or item.name.lower() in name_l:
                return item
        return None


def test_excluded_item_is_removed_and_backfilled():
    from app import agent

    with patch("app.agent.get_index", return_value=FakeIndex()), \
         patch("app.agent._chat", return_value="Updated shortlist."):
        reply, items = agent.handle_recommend(
            history=[],
            constraints_query="graduate management trainee scheme",
            excluded_items=["OPQ32r"],
        )

    names = [i.name for i in items]
    assert "Occupational Personality Questionnaire OPQ32r" not in names, (
        f"FAIL: excluded item leaked back into results: {names}"
    )
    assert "SHL Verify Interactive G+" in names
    assert "Graduate Scenarios" in names
    print("PASS: excluded item correctly removed, remaining items backfilled.")
    print("Returned:", names)


def test_no_exclusions_returns_full_list():
    from app import agent

    with patch("app.agent.get_index", return_value=FakeIndex()), \
         patch("app.agent._chat", return_value="Here is your shortlist."):
        reply, items = agent.handle_recommend(
            history=[],
            constraints_query="graduate management trainee scheme",
            excluded_items=[],
        )

    names = [i.name for i in items]
    assert len(names) == 3
    print("PASS: with no exclusions, full ranked list is returned.")


if __name__ == "__main__":
    test_excluded_item_is_removed_and_backfilled()
    test_no_exclusions_returns_full_list()
    print("\nAll agent exclusion tests passed.")
