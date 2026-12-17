import unittest
from dataclasses import dataclass

from agent_memory.recall import MAX_HIT_CHARS, format_hits, query_tokens, recall


@dataclass
class StubEntry:
    id: str
    data: dict
    type: str = "message"


def entries():
    return [
        StubEntry("e1", {"role": "user", "content": "给 user 模块加缓存"}, "message"),
        StubEntry(
            "e2",
            {
                "role": "tool",
                "content": "AssertionError: expected 3 to equal 13\n1 failed",
            },
            "message",
        ),
        StubEntry("e3", {"role": "assistant", "content": "已修改 src/user.ts"}, "message"),
        StubEntry("e4", {"key": "file:modified", "value": "src/user.ts"}, "fact"),
    ]


class RecallTest(unittest.TestCase):
    def test_hits_compressed_error_text_with_entry_id(self):
        hits = recall(entries(), "AssertionError")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].entry_id, "e2")
        self.assertIn("expected 3 to equal 13", hits[0].text)

    def test_no_hit_returns_empty(self):
        self.assertEqual(recall(entries(), "不存在的关键词"), [])

    def test_entry_type_filter(self):
        self.assertEqual(
            [hit.entry_id for hit in recall(entries(), "user", entry_type="message")],
            ["e1", "e3"],
        )
        self.assertEqual(
            [hit.entry_id for hit in recall(entries(), "user", entry_type="fact")], ["e4"]
        )
        self.assertEqual(recall(entries(), "user", entry_type="compaction"), [])

    def test_path_filter(self):
        hits = recall(entries(), "已修改", path="src/user.ts")
        self.assertEqual([hit.entry_id for hit in hits], ["e3"])
        self.assertEqual(recall(entries(), "已修改", path="src/other.ts"), [])

    def test_backslash_query_matches_forward_slash_text(self):
        hits = recall(entries(), "src\\user.ts")
        self.assertEqual([hit.entry_id for hit in hits], ["e3", "e4"])

    def test_top_k_limits_results(self):
        hits = recall(entries(), "e", top_k=1)
        self.assertEqual(len(hits), 1)

    def test_hit_text_is_truncated(self):
        long_entry = [StubEntry("e9", {"role": "tool", "content": "错误" + "x" * 5000})]
        hits = recall(long_entry, "错误")
        self.assertEqual(len(hits[0].text), MAX_HIT_CHARS)

    def test_neighbors_are_reported(self):
        hits = recall(entries(), "AssertionError")
        self.assertEqual(hits[0].neighbor_ids, ("e1", "e3"))

    def test_empty_query_returns_empty(self):
        self.assertEqual(recall(entries(), "   "), [])

    def test_chinese_query_without_spaces_hits(self):
        hits = recall(entries(), "模块缓存")
        self.assertEqual([hit.entry_id for hit in hits], ["e1"])

    def test_query_tokens_split_cjk_into_bigrams(self):
        self.assertEqual(query_tokens("user模块缓存"), ["user", "模块", "块缓", "缓存"])

    def test_format_hits_reports_no_hit(self):
        self.assertIn("[无命中]", format_hits([]))


if __name__ == "__main__":
    unittest.main()
