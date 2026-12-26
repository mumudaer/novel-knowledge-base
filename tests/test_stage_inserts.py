"""Stage B / Stage C 入库阶段的脏数据回归测试。

日志中记录过的真实故障：
- Stage B: AttributeError: 'list' object has no attribute 'get'
  （narrative_skills 中混入字符串/嵌套列表，insert 时崩溃，导致整本书 Stage B 失败）
- Stage C: AttributeError: 'str' object has no attribute 'get'
  （classic_excerpts 中混入字符串，insert 时崩溃，导致整本书 Stage C 失败）

这些测试使用假 DB / 假 Chroma，不读写真实知识库。
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from stages.stage_b import StageB  # noqa: E402
from stages.stage_c import StageC  # noqa: E402


class FakeCursor:
    def __init__(self):
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))


class FakeConn:
    def __init__(self):
        self.cur = FakeCursor()
        self.commits = 0

    def cursor(self):
        return self.cur

    def commit(self):
        self.commits += 1


class FakeDB:
    def __init__(self):
        self.conn = FakeConn()

    def connect(self):
        return self.conn

    def commit(self):
        self.conn.commit()


class FakeChroma:
    def __init__(self):
        self.upserts = []

    def get_collection(self, name):
        return None

    def upsert_batch(self, name, ids, docs, metas):
        self.upserts.append((name, ids, docs, metas))


def make_stage(cls):
    stage = object.__new__(cls)
    stage.book_name = "测试书"
    stage.category = "玄幻"
    stage.db = FakeDB()
    stage.chroma = FakeChroma()
    return stage


class TestStageBMergeSlices(unittest.TestCase):
    def test_merges_slices_and_ignores_dirty_skills(self):
        results = [
            {
                "chapter_id": "第1章_1",
                "narrative_skills": [
                    "脏字符串",
                    ["嵌套", "列表"],
                    {"skill_name": "伏笔", "analysis": "a", "original_example": "x"},
                ],
            },
            {
                "chapter_id": "第1章_2",
                "narrative_skills": [
                    {"skill_name": "伏笔", "analysis": "重复应去重"},
                    {"skill_name": "反转", "analysis": "b", "original_example": "y"},
                ],
            },
            "非字典项",
        ]
        merged = StageB._merge_slices(results)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["chapter_id"], "第1章")
        names = [s["skill_name"] for s in merged[0]["narrative_skills"]]
        self.assertEqual(names, ["伏笔", "反转"])


class TestStageBInsert(unittest.TestCase):
    def test_insert_survives_dirty_skills(self):
        stage = make_stage(StageB)
        results = [
            {
                "book_name": "测试书",
                "category": "玄幻",
                "chapter_id": "第1章",
                "scene_type": "冲突",
                "narrative_skills": [
                    "脏字符串",
                    ["嵌套", "列表"],
                    {"skill_name": "伏笔", "analysis": "a", "original_example": "x"},
                ],
            },
            {
                "book_name": "测试书",
                "category": "玄幻",
                "chapter_id": "第2章",
                # 字段类型错误也不应崩溃
                "narrative_skills": "不是列表",
            },
        ]
        stats = stage.insert(results)

        self.assertEqual(stats, {"skills_db": 1, "skills_chroma": 1})
        self.assertEqual(len(stage.db.conn.cur.executed), 1)
        self.assertEqual(stage.db.conn.commits, 1)
        self.assertEqual(len(stage.chroma.upserts), 1)
        name, ids, docs, metas = stage.chroma.upserts[0]
        self.assertEqual(name, "novel_skills")
        self.assertEqual(len(ids), 1)
        self.assertIn("伏笔", docs[0])
        self.assertEqual(metas[0]["skill_name"], "伏笔")


class TestStageCInsert(unittest.TestCase):
    def test_insert_survives_dirty_excerpts_and_mappings(self):
        stage = make_stage(StageC)
        results = [
            {
                "book_name": "测试书",
                "category": "玄幻",
                "chapter_id": "第1章",
                "author_fingerprint": {
                    "preferred_verbs": "不是列表",
                    "preferred_adjectives": ["冷", {"bad": 1}],
                    "narrative_perspective": "第一人称",
                },
                "sensory_mappings": [
                    "脏字符串",
                    {"emotion": "紧张", "show_not_tell": "手心出汗", "analysis": "a"},
                ],
                "classic_excerpts": [
                    "脏字符串",
                    {"excerpt_text": "夜色像墨一样压下来，城门缓缓合拢。", "style_tag": "肃杀"},
                    {"excerpt_text": "", "style_tag": "空摘录应跳过"},
                ],
            }
        ]
        stats = stage.insert(results)

        self.assertEqual(stats["fingerprints_db"], 1)
        self.assertEqual(stats["sensory_db"], 1)
        self.assertEqual(stats["sensory_chroma"], 1)
        self.assertEqual(stats["excerpts_chroma"], 1)
        self.assertEqual(stage.db.conn.commits, 1)

        names = [u[0] for u in stage.chroma.upserts]
        self.assertEqual(names, ["sensory_details", "classic_excerpts"])
        excerpt_docs = stage.chroma.upserts[1][2]
        self.assertEqual(excerpt_docs, ["夜色像墨一样压下来，城门缓缓合拢。"])


if __name__ == "__main__":
    unittest.main()
