"""core/utils.py 与 core/ollama_client.py 的基础单元测试（仅依赖标准库 unittest）。

运行：venv/Scripts/python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.utils import as_dict_list, clean_novel_text, generate_id  # noqa: E402
from core.ollama_client import safe_parse_json  # noqa: E402


class TestAsDictList(unittest.TestCase):
    def test_normal_list_of_dicts_is_kept(self):
        data = [{"skill_name": "a"}, {"skill_name": "b"}]
        self.assertEqual(as_dict_list(data), data)

    def test_non_dict_items_are_dropped(self):
        data = ["字符串脏数据", ["嵌套", "数组"], {"ok": 1}, None, 42]
        self.assertEqual(as_dict_list(data), [{"ok": 1}])

    def test_single_dict_is_wrapped(self):
        self.assertEqual(as_dict_list({"a": 1}), [{"a": 1}])

    def test_scalar_and_empty_values(self):
        for value in (None, "", "text", 0, False):
            self.assertEqual(as_dict_list(value), [])


class TestGenerateId(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(generate_id("书", "第1章", "技法"), generate_id("书", "第1章", "技法"))

    def test_parts_boundary_safe(self):
        # JSON 序列化避免 "a|b"+"c" 与 "a"+"b|c" 冲突
        self.assertNotEqual(generate_id("a|b", "c"), generate_id("a", "b|c"))


class TestSafeParseJson(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(safe_parse_json('{"a": 1}'), {"a": 1})

    def test_fenced_json(self):
        self.assertEqual(safe_parse_json('```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})

    def test_text_around_json(self):
        self.assertEqual(
            safe_parse_json('说明文字 {"a": {"b": 2}} 结尾'),
            {"a": {"b": 2}},
        )

    def test_unclosed_json_is_repaired(self):
        self.assertEqual(safe_parse_json('{"a": 1'), {"a": 1})

    def test_unparseable_or_non_object_returns_none(self):
        self.assertIsNone(safe_parse_json(""))
        with self.assertLogs("core.ollama_client", level="WARNING"):
            self.assertIsNone(safe_parse_json("完全不是 JSON"))
            self.assertIsNone(safe_parse_json("[1, 2, 3]"))


class TestCleanNovelText(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(clean_novel_text(""), "")

    def test_normalizes_newlines_and_whitespace(self):
        text = "  第一段\r\n\r\n\r\n\r\n第二段   "
        self.assertEqual(clean_novel_text(text), "第一段\n\n第二段")


if __name__ == "__main__":
    unittest.main()
