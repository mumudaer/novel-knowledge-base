"""审计问题修复的回归测试。

覆盖：
- 原先必定 500 的检索端点（plot / worldbuilding / character / style）与列映射
- Prompt system/user 分割与 JSON 模板定位
- init_tables 非破坏性迁移（保留旧表数据、补 chapter_id / original_example）
- hybrid_search 过滤下推、结构统一、配额、异常降级
- excerpt 搜索按集合元数据构造 where 与异常隔离
- context_analyzer 阶段归一化 / key_elements 归一化 / 正文写作回退
- creative context-push 的 scene_type / description_type 过滤与空条件
- Stage A 断点缓存校验与空摘要覆盖规则
- novel_analyzer Layer 1 缓存校验 / Layer 2 入参
- Stage Q 阈值、check_stage_b、check_stage_h
- Stage I 对话正则、字数、描写占比
- Stage O 节点 ID、中文数字章节排序、characters 归一化
- Stage H 5 列入库与日志 f-string
- Stage N 按书过滤
- BaseStage save_cache 不修改入参 / run_parallel 合并缓存与堆栈日志 / 质量检查开关
- run_advanced_stages 增量书目判断
- Chroma reset 幂等与 embedding 缺失不降级
- Graph 损坏备份与原子保存
- 低风险项：CORS/可选鉴权、get_model_config、logging 不在 import 时创建文件

所有测试只使用内存数据库或临时目录，不读写真实知识库。
"""
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import networkx as nx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from api.routes import character, creative, excerpt, plot, style, worldbuilding  # noqa: E402
from core import chroma_client as chroma_client_mod  # noqa: E402
from core import graph as graph_mod  # noqa: E402
from core import search_utils  # noqa: E402
from core.context_analyzer import ContextAnalyzer  # noqa: E402
from core.db import DatabaseManager  # noqa: E402
from core.graph import GraphManager  # noqa: E402
from core.ollama_client import (  # noqa: E402
    _find_json_template_start,
    estimate_tokens,
    split_system_and_user,
)
from config.settings import get_model_config  # noqa: E402
from stages.base import BaseStage  # noqa: E402
from stages.stage_a import StageA  # noqa: E402
from stages.stage_h import StageH  # noqa: E402
from stages.stage_i import (  # noqa: E402
    StageI,
    _count_description_chars,
    _extract_dialogue_chars,
    _strip_whitespace,
)
from stages.stage_n import StageN  # noqa: E402
from stages.stage_o import StageO  # noqa: E402
from stages.stage_q import QualityChecker, QualityIssue  # noqa: E402


class _MemoryDBTestCase(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager(":memory:")
        with redirect_stdout(io.StringIO()):
            self.db.init_tables()
        self.cursor = self.db.connect().cursor()
        self._patches = []

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self.db.close()

    def _patch(self, target, **kwargs):
        p = patch(target, **kwargs)
        self._patches.append(p)
        return p.start()


class FakeChroma:
    """可配置返回 ids / 抛错的 Chroma 替身。"""

    def __init__(self, ids=None, failing=()):
        self.ids = ids if ids is not None else {}
        self.failing = set(failing)
        self.calls = []

    def query(self, collection_name, query_texts, n_results=5, where=None):
        self.calls.append(
            {
                "collection": collection_name,
                "query_texts": query_texts,
                "n_results": n_results,
                "where": where,
            }
        )
        if collection_name in self.failing:
            raise RuntimeError(f"collection {collection_name} unavailable")
        hit_ids = self.ids.get(collection_name, [f"{collection_name}-1"])
        return {
            "ids": [hit_ids],
            "documents": [[f"来自 {collection_name} 的样本" for _ in hit_ids]],
            "metadatas": [
                [{"collection": collection_name} for _ in hit_ids]
            ],
        }


# ===================== 1. H1 / M3 / M1 API 端点 =====================


class TestFixedApiEndpoints(_MemoryDBTestCase):
    def setUp(self):
        super().setUp()
        c = self.cursor
        c.execute(
            "INSERT INTO plot_lines (id, book_name, line_type, theme, milestones_json) "
            "VALUES (?,?,?,?,?)",
            ("pl1", "测试书", "subplot", "支线成长", '["里程碑1"]'),
        )
        c.execute(
            "INSERT INTO plot_foreshadowing (id, book_name, hook_name, status) "
            "VALUES (?,?,?,?)",
            ("fs1", "测试书", "古玉来历", "未填"),
        )
        c.execute(
            "INSERT INTO chapter_functions "
            "(id, book_name, chapter_id, function_type, structure_pattern_json) "
            "VALUES (?,?,?,?,?)",
            ("cf1", "测试书", "第1章", "铺垫", '{"pattern":"起承转合"}'),
        )
        c.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m1", "测试书", "玄幻", 1, "少年成长", "家族冲突", '["b1"]', "从弱到强"),
        )
        c.execute(
            "INSERT INTO emotion_transition_patterns "
            "(id, book_name, transition_type, foreshadowing_method, original_example) "
            "VALUES (?,?,?,?,?)",
            ("et1", "测试书", "信任到背叛", "细节暗示", "原文示例"),
        )
        c.execute(
            "INSERT INTO world_settings (id, book_name, module, entity) VALUES (?,?,?,?)",
            ("w1", "测试书", "力量体系", "灵力"),
        )
        c.execute(
            "INSERT INTO world_settings (id, book_name, module, entity) VALUES (?,?,?,?)",
            ("w2", "测试书", "世界观", "乙设定"),
        )
        c.executemany(
            "INSERT INTO conflict_escalation "
            "(id, book_name, conflict_line, escalation_steps_json, escalation_pattern) "
            "VALUES (?,?,?,?,?)",
            [
                ("ce1", "测试书", "家族冲突", '["试探","摊牌"]', "逐级升级"),
                ("ce2", "测试书", "宗门冲突", '["初遇","决裂"]', "对立加深"),
            ],
        )
        c.execute(
            "INSERT INTO character_behavior_marks "
            "(id, book_name, character_name, habitual_actions, behavior_samples_json) "
            "VALUES (?,?,?,?,?)",
            ("cb1", "测试书", "甲", "摸鼻子", '["样本1"]'),
        )
        c.execute(
            "INSERT INTO author_fingerprints "
            "(id, book_name, verbs, adjectives, imagery, transitions, narrative_perspective, sentence_rhythm) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("af1", "测试书", "跑,跳", "冷,硬", "月", "切", "第三人称", "短句"),
        )
        c.execute(
            "INSERT INTO transition_samples "
            "(id, book_name, chapter_id, transition_type, original_text, technique_analysis) "
            "VALUES (?,?,?,?,?,?)",
            ("ts1", "测试书", "第1章", "时间跳跃", "三年后。", "留白"),
        )
        c.execute(
            "INSERT INTO narrative_distance "
            "(id, book_name, chapter_id, distance_type, trigger_reason, original_example) "
            "VALUES (?,?,?,?,?,?)",
            ("nd1", "测试书", "第1章", "拉远", "情绪爆发", "示例"),
        )
        c.execute(
            "INSERT INTO show_tell_patterns "
            "(id, book_name, chapter_id, pattern_type, switching_triggers, original_example) "
            "VALUES (?,?,?,?,?,?)",
            ("st1", "测试书", "第1章", "show", "紧张", "示例"),
        )
        self.db.commit()

        for mod in (plot, worldbuilding, character, style, creative, search_utils):
            self._patch(f"{mod.__name__}.get_db_manager", return_value=self.db)

    def test_plot_endpoints_return_dict_rows(self):
        subplots = plot.get_subplots("测试书", 50, 0)
        self.assertTrue(subplots["success"])
        self.assertEqual(subplots["data"][0]["milestones"], ["里程碑1"])
        self.assertEqual(subplots["data"][0]["line_type"], "subplot")

        fs = plot.get_foreshadowing("测试书", None, 50, 0)
        self.assertEqual(fs["data"][0]["hook_name"], "古玉来历")
        self.assertEqual(fs["data"][0]["status"], "未填")

        cf = plot.get_chapter_functions("测试书", None, 50)
        self.assertEqual(cf["data"][0]["structure_pattern"], {"pattern": "起承转合"})

        vol = plot.get_volume_outlines("测试书", 50, 0)
        self.assertEqual(vol["data"][0]["beats"], ["b1"])
        self.assertEqual(vol["data"][0]["theme"], "少年成长")

        et = plot.get_emotion_transitions("测试书", 50, 0)
        self.assertEqual(et["data"][0]["original_example"], "原文示例")

    def test_worldbuilding_conflicts_queries_conflict_escalation(self):
        res = worldbuilding.get_conflicts("测试书", limit=50, offset=0)
        self.assertTrue(res["success"])
        self.assertEqual(res["total"], 2)
        first = res["data"][0]
        self.assertEqual(
            set(first.keys()),
            {
                "id",
                "book_name",
                "conflict_line",
                "escalation_steps",
                "escalation_pattern",
            },
        )
        self.assertEqual(first["conflict_line"], "宗门冲突")
        self.assertEqual(first["escalation_steps"], ["初遇", "决裂"])
        self.assertEqual(first["escalation_pattern"], "对立加深")

        # limit / offset 生效
        page = worldbuilding.get_conflicts("测试书", limit=1, offset=1)
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["data"][0]["conflict_line"], "家族冲突")
        self.assertEqual(page["data"][0]["escalation_steps"], ["试探", "摊牌"])

    def test_character_behavior_uses_sql_without_collection(self):
        res = character.get_behavior_marks("测试书", None)
        self.assertEqual(res["total"], 1)
        item = res["data"][0]
        self.assertEqual(item["behavior_samples"], ["样本1"])
        self.assertEqual(item["source"], "structured")

    def test_style_endpoints_fix_column_mapping(self):
        fp = style.get_style_fingerprint("测试书", None, 20)
        self.assertEqual(fp["total"], 1)
        self.assertEqual(fp["data"][0]["verbs"], ["跑", "跳"])
        self.assertEqual(fp["data"][0]["source"], "structured")

        tr = style.get_transition_samples("测试书", None, 10)
        self.assertEqual(tr["data"][0]["original_text"], "三年后。")
        self.assertEqual(tr["data"][0]["technique_analysis"], "留白")

        nd = style.get_narrative_distance("测试书", None, 20)
        self.assertEqual(nd["data"][0]["trigger_reason"], "情绪爆发")
        self.assertIn("original_example", nd["data"][0])

        st = style.get_show_tell_patterns("测试书", None, 20)
        self.assertEqual(st["data"][0]["switching_triggers"], "紧张")
        self.assertIn("original_example", st["data"][0])

    def test_comprehensive_plot_falls_back_to_sql_when_chroma_empty(self):
        chroma = FakeChroma(ids={"macro_outlines_kb": []})
        self._patch(f"{creative.__name__}.get_chroma_manager", return_value=chroma)
        req = creative.ComprehensiveSearchRequest(
            text="少年在宗门中成长并面对家族冲突", dimensions=["plot"], limit=3
        )
        res = creative.search_comprehensive(req)
        self.assertEqual(len(res["data"]["plot"]), 1)
        self.assertEqual(res["data"]["plot"][0]["source"], "macro_outlines")
        self.assertIn("少年成长", res["data"]["plot"][0]["text"])


# ===================== 2. Core 搜索工具 =====================


class TestHybridSearch(_MemoryDBTestCase):
    def setUp(self):
        super().setUp()
        c = self.cursor
        c.executemany(
            "INSERT INTO dialogue_samples "
            "(id, book_name, chapter_id, scene_type, original_text, subtext) "
            "VALUES (?,?,?,?,?,?)",
            [
                ("d1", "书A", "第1章", "冲突", "文本1", "潜台词1"),
                ("d2", "书A", "第1章", "冲突", "文本2", "潜台词2"),
                ("d3", "书B", "第2章", "日常", "文本3", "潜台词3"),
            ],
        )
        self.db.commit()
        self._patch(f"{search_utils.__name__}.get_db_manager", return_value=self.db)

    def _search(self, chroma, **kwargs):
        self._patch(f"{search_utils.__name__}.get_chroma_manager", return_value=chroma)
        params = dict(
            table="dialogue_samples",
            collection="dialogue_samples_kb",
            columns=["id", "book_name", "scene_type", "original_text"],
            query="紧张对话",
            filters={"book_name": "书A", "scene_type": "冲突"},
            limit=2,
        )
        params.update(kwargs)
        return search_utils.hybrid_search(**params)

    def test_filters_pushed_down_and_results_are_full_rows(self):
        chroma = FakeChroma(ids={"dialogue_samples_kb": ["d2", "d1"]})
        results = self._search(chroma)
        self.assertEqual(chroma.calls[0]["where"], {
            "$and": [{"book_name": "书A"}, {"scene_type": "冲突"}]
        })
        self.assertEqual([r["id"] for r in results], ["d2", "d1"])
        self.assertTrue(all(r["source"] == "semantic" for r in results))
        self.assertEqual(results[0]["original_text"], "文本2")
        self.assertEqual(
            set(results[0].keys()),
            {"id", "book_name", "scene_type", "original_text", "source"},
        )

    def test_structured_quota_preserved_and_deduplicated(self):
        chroma = FakeChroma(ids={"dialogue_samples_kb": ["d2"]})
        results = self._search(chroma)
        self.assertEqual([r["id"] for r in results], ["d2", "d1"])
        self.assertEqual(
            [r["source"] for r in results], ["semantic", "structured"]
        )
        self.assertEqual(len(chroma.calls[0]["where"]["$and"]), 2)

    def test_semantic_hit_outside_filters_is_dropped(self):
        # 语义命中 d3（书B/日常），但 SQL 二次取回会按过滤条件排除
        chroma = FakeChroma(ids={"dialogue_samples_kb": ["d3"]})
        results = self._search(chroma, limit=1)
        self.assertEqual([r["id"] for r in results], ["d1"])
        self.assertEqual(results[0]["source"], "structured")

    def test_chroma_failure_degrades_to_sql(self):
        chroma = FakeChroma(failing={"dialogue_samples_kb"})
        with self.assertLogs("core.search_utils", level="WARNING") as cm:
            results = self._search(chroma)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["source"] == "structured" for r in results))
        self.assertTrue(any("降级" in line for line in cm.output))

    def test_collection_none_skips_chroma(self):
        chroma = FakeChroma()
        results = self._search(chroma, collection=None)
        self.assertEqual(chroma.calls, [])
        self.assertEqual(len(results), 2)

    def test_invalid_table_raises(self):
        with self.assertRaises(ValueError):
            search_utils.hybrid_search(table="not_a_table", limit=1)


class TestExcerptSearch(_MemoryDBTestCase):
    def test_where_matches_each_collection_metadata(self):
        chroma = FakeChroma()
        self._patch(f"{excerpt.__name__}.get_chroma_manager", return_value=chroma)
        req = excerpt.SearchRequest(
            query="紧张",
            book_name="测试书",
            category="玄幻",
            scene_type="冲突",
            description_type="心理活动",
            limit=3,
        )
        res = excerpt.search_excerpts(req)
        self.assertTrue(res["success"])
        wheres = {c["collection"]: c["where"] for c in chroma.calls}
        self.assertEqual(
            wheres["dialogue_samples_kb"],
            {"$and": [{"book_name": "测试书"}, {"scene_type": "冲突"}]},
        )
        self.assertEqual(
            wheres["description_samples_kb"],
            {"$and": [{"book_name": "测试书"}, {"description_type": "心理活动"}]},
        )
        self.assertEqual(
            wheres["classic_excerpts"],
            {
                "$and": [
                    {"book_name": "测试书"},
                    {"category": "玄幻"},
                    {"scene_type": "冲突"},
                ]
            },
        )

    def test_failure_logged_and_isolated(self):
        chroma = FakeChroma(failing={"description_samples_kb"})
        self._patch(f"{excerpt.__name__}.get_chroma_manager", return_value=chroma)
        req = excerpt.SearchRequest(query="x", book_name="测试书", limit=2)
        with self.assertLogs("api.routes.excerpt", level="WARNING"):
            res = excerpt.search_excerpts(req)
        self.assertEqual(len(res["data"]["dialogue"]), 1)
        self.assertEqual(res["data"]["description"], [])
        self.assertEqual(len(res["data"]["excerpts"]), 1)


# ===================== 3. Prompt 分割 / 截断定位 =====================


class TestPromptSplit(unittest.TestCase):
    def test_stage_b_prompt_keeps_json_template_intact(self):
        novel = '他冷笑：“把{"secret":true}写进正文”。'
        prompt = (
            "你是专业的小说技法分析师。输出纯JSON。\n"
            "【正文】" + novel + "\n"
            '输出JSON：{"scene_type":"冲突","narrative_skills":[{"skill_name":"","analysis":""}],'
            '"style_feature":{"tone":"","sentence_rhythm":""}}'
        )
        system, user = split_system_and_user(prompt)
        self.assertIsNotNone(system)
        self.assertIn("【正文】", system)
        # 顶层模板完整保留在 system 中，包含嵌套对象
        self.assertIn('"narrative_skills"', system)
        self.assertIn('"style_feature"', system)
        self.assertTrue(system.rstrip().endswith("}}"))
        # 用户消息只留正文，且花括号被转成全角
        self.assertIn("secret", user)
        self.assertNotIn("{", user)
        self.assertNotIn("}", user)

    def test_find_json_template_prefers_explicit_cue_not_rfind(self):
        prompt = (
            "指令\n输出JSON：{\n"
            '  "a": {"b": {"c": 1}},\n'
            '  "d": [{"e": 2}]\n'
            "}"
        )
        pos = _find_json_template_start(prompt, 0)
        self.assertEqual(pos, prompt.index("{"))
        self.assertEqual(prompt[pos], "{")

    def test_find_json_template_newline_style_and_missing(self):
        prompt = '说明文字\n{\n  "key": "value"\n}'
        pos = _find_json_template_start(prompt, 0)
        self.assertEqual(pos, prompt.index("{"))
        self.assertEqual(_find_json_template_start("没有模板", 0), -1)

    def test_no_marker_returns_original_prompt(self):
        prompt = "纯文本没有正文标记"
        self.assertEqual(split_system_and_user(prompt), (None, prompt))

    def test_estimate_tokens_counts_chinese_and_ascii(self):
        self.assertGreater(estimate_tokens("中文字符"), estimate_tokens("abcd"))


# ===================== 4. 数据库非破坏性初始化 =====================


class TestInitTablesNonDestructive(unittest.TestCase):
    def test_keeps_legacy_tables_and_adds_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "legacy.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE emotion_transition_patterns "
                "(id TEXT PRIMARY KEY, book_name TEXT, transition_type TEXT, foreshadowing_method TEXT)"
            )
            conn.execute(
                "INSERT INTO emotion_transition_patterns VALUES ('e1','书','转折','铺垫')"
            )
            conn.execute(
                "CREATE TABLE skills "
                "(id TEXT PRIMARY KEY, book_name TEXT, skill_name TEXT, analysis TEXT, original_example TEXT)"
            )
            conn.execute(
                "INSERT INTO skills VALUES ('s1','书','伏笔','分析','原文')"
            )
            conn.commit()
            conn.close()

            db = DatabaseManager(db_path)
            try:
                with redirect_stdout(io.StringIO()):
                    db.init_tables()
                cursor = db.connect().cursor()

                et_cols = [r[1] for r in cursor.execute(
                    "PRAGMA table_info(emotion_transition_patterns)"
                ).fetchall()]
                self.assertIn("original_example", et_cols)
                row = cursor.execute(
                    "SELECT id, transition_type, original_example "
                    "FROM emotion_transition_patterns WHERE id='e1'"
                ).fetchone()
                self.assertEqual(row, ("e1", "转折", ""))

                skill_cols = [r[1] for r in cursor.execute(
                    "PRAGMA table_info(skills)"
                ).fetchall()]
                self.assertIn("chapter_id", skill_cols)
                srow = cursor.execute(
                    "SELECT id, skill_name, original_example FROM skills WHERE id='s1'"
                ).fetchone()
                self.assertEqual(srow, ("s1", "伏笔", "原文"))

                tables = {
                    r[0]
                    for r in cursor.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertIn("plot_arcs", tables)
                # 再次初始化应幂等
                with redirect_stdout(io.StringIO()):
                    db.init_tables()
            finally:
                db.close()


    def test_plot_arcs_legacy_pk_migrated_to_composite_and_keeps_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "legacy_plot_arcs.db")
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE plot_arcs (chapter_id TEXT PRIMARY KEY, book_name TEXT, "
                "category TEXT, summary TEXT, character_state_json TEXT)"
            )
            conn.execute(
                "INSERT INTO plot_arcs VALUES ('第1章','书A','玄幻','A的摘要','{}')"
            )
            conn.execute(
                "INSERT INTO plot_arcs VALUES ('第2章','书B','玄幻','B的摘要','{}')"
            )
            conn.commit()
            conn.close()

            db = DatabaseManager(db_path)
            try:
                with redirect_stdout(io.StringIO()):
                    db.init_tables()
                cursor = db.connect().cursor()
                info = cursor.execute("PRAGMA table_info(plot_arcs)").fetchall()
                pk_cols = [r[1] for r in sorted(info, key=lambda r: r[5]) if r[5] > 0]
                self.assertEqual(pk_cols, ["book_name", "chapter_id"])

                # 旧数据保留
                rows = cursor.execute(
                    "SELECT book_name, summary FROM plot_arcs ORDER BY chapter_id"
                ).fetchall()
                self.assertEqual(rows, [("书A", "A的摘要"), ("书B", "B的摘要")])

                # 不同书的同名章节可共存，不再互相覆盖
                cursor.execute(
                    "INSERT INTO plot_arcs VALUES ('第1章','书B','玄幻','B的第1章','{}')"
                )
                cursor.execute(
                    "INSERT OR REPLACE INTO plot_arcs VALUES ('第1章','书A','玄幻','A的新摘要','{}')"
                )
                db.commit()
                rows = cursor.execute(
                    "SELECT book_name, chapter_id, summary FROM plot_arcs "
                    "WHERE chapter_id='第1章' ORDER BY book_name"
                ).fetchall()
                self.assertEqual(
                    rows, [("书A", "第1章", "A的新摘要"), ("书B", "第1章", "B的第1章")]
                )
                self.assertEqual(
                    cursor.execute("SELECT COUNT(*) FROM plot_arcs").fetchone()[0], 3
                )
                # 迁移幂等
                with redirect_stdout(io.StringIO()):
                    db.init_tables()
                self.assertEqual(
                    cursor.execute("SELECT COUNT(*) FROM plot_arcs").fetchone()[0], 3
                )
            finally:
                db.close()


class TestManifestBackup(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.manifest_path = os.path.join(self._tmp.name, "process_manifest.json")
        p = patch("core.utils.MANIFEST_FILE", self.manifest_path)
        p.start()
        self.addCleanup(p.stop)

    def test_save_manifest_keeps_previous_version_in_bak(self):
        from core.utils import load_manifest, save_manifest

        save_manifest({"completed_books": ["A"], "book_progress": {}})
        save_manifest({"completed_books": ["A", "B"], "book_progress": {}})
        with open(self.manifest_path, encoding="utf-8") as f:
            current = json.load(f)
        with open(self.manifest_path + ".bak", encoding="utf-8") as f:
            backup = json.load(f)
        self.assertEqual(current["completed_books"], ["A", "B"])
        self.assertEqual(backup["completed_books"], ["A"])
        self.assertFalse(os.path.exists(self.manifest_path + ".bak.tmp"))

    def test_load_manifest_falls_back_to_bak_when_main_corrupted(self):
        from core.utils import load_manifest, save_manifest

        save_manifest({"completed_books": ["A"], "book_progress": {}})
        save_manifest({"completed_books": ["A", "B"], "book_progress": {}})
        Path(self.manifest_path).write_text("{broken json", encoding="utf-8")
        data = load_manifest()
        self.assertEqual(data["completed_books"], ["A"])
        self.assertEqual(data["current_processing"], None)
        self.assertEqual(data["book_progress"], {})


# ===================== 5. ContextAnalyzer / context-push =====================


class TestContextAnalyzer(unittest.TestCase):
    def test_normalize_stage_aliases_and_none(self):
        self.assertEqual(ContextAnalyzer._normalize_stage(None), "")
        self.assertEqual(ContextAnalyzer._normalize_stage("正文"), "正文写作")
        self.assertEqual(ContextAnalyzer._normalize_stage("修改润色"), "修改打磨")
        self.assertEqual(ContextAnalyzer._normalize_stage("正文写作"), "正文写作")
        self.assertEqual(ContextAnalyzer._normalize_stage("未知阶段"), "")

    def test_normalize_key_elements_string_and_list(self):
        self.assertEqual(
            ContextAnalyzer._normalize_key_elements("宗门，少年, 成长"),
            ["宗门", "少年", "成长"],
        )
        self.assertEqual(
            ContextAnalyzer._normalize_key_elements(["甲", "", None, "乙"]),
            ["甲", "乙"],
        )
        self.assertEqual(ContextAnalyzer._normalize_key_elements(None), [])

    def test_analyze_context_with_none_stage_and_string_key_elements(self):
        analyzer = ContextAnalyzer()
        llm_json = json.dumps(
            {
                "scene_type": "正文写作",
                "sub_type": "感情线对话",
                "mood": "暧昧",
                "key_elements": "宗门,少年",
                "confidence": 8,
            },
            ensure_ascii=False,
        )
        with patch(
            "core.context_analyzer.ollama_chat", return_value=llm_json
        ) as mocked:
            res = analyzer.analyze_context("正文片段", None, "玄幻")
        self.assertEqual(mocked.call_args[0][2], "CTX")
        self.assertEqual(res["key_elements"], ["宗门", "少年"])
        excerpts = res["query_strategy"]["excerpts"]
        dialogue = [e for e in excerpts if e.get("table") == "dialogue_samples"]
        self.assertEqual(len(dialogue), 1)
        self.assertEqual(dialogue[0]["scene_type"], ["告白", "亲密"])
        self.assertEqual(dialogue[0]["query"], "宗门 少年")

    def test_action_subtype_uses_real_climax_excerpt_type(self):
        analyzer = ContextAnalyzer()
        strategy = analyzer._map_to_query_strategy(
            {"scene_type": "正文写作", "sub_type": "打斗场景", "key_elements": ["出剑"]},
            "正文写作",
        )
        climax = [
            e for e in strategy["excerpts"] if e.get("table") == "climax_excerpts"
        ]
        self.assertEqual(climax[0]["type"], "决战")

    def test_map_strategy_falls_back_to_general_body_writing(self):
        analyzer = ContextAnalyzer()
        strategy = analyzer._map_to_query_strategy(
            {"scene_type": "", "sub_type": "未知类型", "key_elements": "少年，成长"},
            None,
        )
        tables = [e["table"] for e in strategy["excerpts"]]
        self.assertIn("dialogue_samples", tables)
        self.assertIn("description_samples", tables)
        for item in strategy["excerpts"]:
            self.assertEqual(item["query"], "少年 成长")

    def test_default_result_normalizes_stage(self):
        res = ContextAnalyzer()._get_default_result("正文")
        self.assertEqual(res["detected_scene"], "正文写作")


class TestCreativeContextPushFilters(_MemoryDBTestCase):
    def setUp(self):
        super().setUp()
        c = self.cursor
        c.executemany(
            "INSERT INTO dialogue_samples "
            "(id, book_name, scene_type, original_text, subtext) VALUES (?,?,?,?,?)",
            [
                ("d1", "测试书", "亲密关系", "他轻轻靠近她。", "暧昧"),
                ("d2", "测试书", "冲突", "两人争执不下。", "对抗"),
            ],
        )
        c.executemany(
            "INSERT INTO description_samples "
            "(id, book_name, description_type, original_text, technique_analysis) "
            "VALUES (?,?,?,?,?)",
            [
                ("ds1", "测试书", "心理活动", "她心跳加快。", "内心独白"),
                ("ds2", "测试书", "环境氛围", "月色如水。", "以景衬情"),
            ],
        )
        self.db.commit()
        self._patch(f"{creative.__name__}.get_db_manager", return_value=self.db)

    def test_query_table_generic_requires_condition(self):
        cols = ["book_name", "scene_type", "original_text", "subtext"]
        self.assertEqual(
            creative._query_table_generic(self.cursor, "dialogue_samples", cols),
            [],
        )
        rows = creative._query_table_generic(
            self.cursor,
            "dialogue_samples",
            cols,
            filters={"scene_type": "亲密关系"},
        )
        self.assertEqual([r["original_text"] for r in rows], ["他轻轻靠近她。"])
        # 非法字段名被忽略，不会拼进 SQL
        rows = creative._query_table_generic(
            self.cursor,
            "dialogue_samples",
            cols,
            filters={"scene_type OR 1=1; --": "x"},
        )
        self.assertEqual(rows, [])

    def test_query_table_generic_splits_tokens_and_ands_filters(self):
        cols = ["book_name", "scene_type", "original_text", "subtext"]
        # 多关键词按 OR 拆词匹配：两个字都命中不同行
        rows = creative._query_table_generic(
            self.cursor, "dialogue_samples", cols, query_text="靠近 争执"
        )
        self.assertEqual({r["original_text"] for r in rows}, {"他轻轻靠近她。", "两人争执不下。"})
        # 过滤条件是硬约束：即使 query 命中“争执”，scene_type 不符也不返回
        rows = creative._query_table_generic(
            self.cursor,
            "dialogue_samples",
            cols,
            query_text="靠近 争执",
            filters={"scene_type": "亲密关系"},
        )
        self.assertEqual([r["original_text"] for r in rows], ["他轻轻靠近她。"])
        # 过滤值支持列表（列表内 OR），用于“告白/亲密”这类多标签
        rows = creative._query_table_generic(
            self.cursor,
            "dialogue_samples",
            cols,
            filters={"scene_type": ["亲密关系", "冲突"]},
        )
        self.assertEqual(len(rows), 2)
        # 中文多词空格拼接的 query 不再作为单个 LIKE 短语失效
        rows = creative._query_table_generic(
            self.cursor, "dialogue_samples", cols, query_text="靠近 不存在词"
        )
        self.assertEqual([r["original_text"] for r in rows], ["他轻轻靠近她。"])

    def test_context_push_passes_scene_and_description_filters(self):
        class FakeAnalyzer:
            def analyze_context(self, context_text, creation_stage=None, genre=None):
                return {
                    "detected_scene": "正文写作",
                    "detected_sub_type": "感情线对话",
                    "detected_mood": "暧昧",
                    "query_strategy": {
                        "excerpts": [
                            {"table": "dialogue_samples", "scene_type": "亲密关系"},
                            {"table": "description_samples", "description_type": "心理活动"},
                            {"table": "dialogue_samples"},
                        ],
                        "techniques": [],
                        "structure_tips": [],
                        "common_mistakes": [],
                    },
                }

        req = creative.ContextPushRequest(
            context_text="暧昧场景", creation_stage="正文写作", project_name="p"
        )
        with patch(
            "core.context_analyzer.get_context_analyzer", return_value=FakeAnalyzer()
        ):
            res = creative.context_aware_push(req)
        excerpts = res["data"]["recommended"]["excerpts"]
        self.assertEqual(len(excerpts), 2)
        self.assertEqual({e["type"] for e in excerpts}, {"dialogue", "description"})
        dialogue = next(e for e in excerpts if e["type"] == "dialogue")
        self.assertEqual(dialogue["scene_type"], "亲密关系")
        description = next(e for e in excerpts if e["type"] == "description")
        self.assertEqual(description["desc_type"], "心理活动")


# ===================== 6. Stage A 与 novel_analyzer =====================


class FakeGraph:
    def __init__(self):
        self.g = nx.DiGraph()
        self.saved = 0

    def load(self):
        return self.g

    def save(self):
        self.saved += 1


class TestStageACacheAndInsert(_MemoryDBTestCase):
    def _make_stage(self, tmp, cache_file):
        stage = object.__new__(StageA)
        stage.book_name = "测试书"
        stage.category = "玄幻"
        stage.cache_file = cache_file
        stage.window_file = os.path.join(tmp, "window.json")
        stage.logger = logging.getLogger("stage.A.test")
        return stage

    @staticmethod
    def _cache_item(chap, summary="有效缓存摘要" * 10, **extra):
        item = {
            "id": chap["id"],
            "text_hash": hashlib.md5(chap.get("text", "")[:200].encode()).hexdigest(),
            "summary": summary,
            "character_state": {"甲": "状态"},
            "key_events": [{"event": "旧事件", "impact": "影响"}],
            "scene_transitions": {"count": 1, "methods": ["时间跳跃"]},
            "information_flow": {"new_info": ["线索"]},
            "emotion_arc": "平静→紧张",
            "time_progression": "次日",
        }
        item.update(extra)
        return item

    def test_valid_full_cache_restored_without_llm_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            chapters = [
                {"id": "c1", "text": "第一章正文内容"},
                {"id": "c2", "text": "第二章正文内容"},
            ]
            cache = {
                "stage": "A",
                "inferred_category": "奇幻",
                "protagonist_names": ["甲"],
                "data": [self._cache_item(c) for c in chapters],
            }
            cache_file = os.path.join(tmp, "a_cache.json")
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            stage = self._make_stage(tmp, cache_file)
            with patch(
                "stages.stage_a.ollama_chat", side_effect=AssertionError("不应调用LLM")
            ):
                processed, cat, protagonists = stage.run(chapters)
            self.assertEqual(cat, "奇幻")
            self.assertEqual(protagonists, {"甲"})
            self.assertEqual(len(processed), 2)
            self.assertEqual(processed[0]["summary"], "有效缓存摘要" * 10)
            self.assertEqual(processed[0]["key_events"][0]["event"], "旧事件")
            self.assertEqual(
                processed[0]["scene_transitions"]["methods"], ["时间跳跃"]
            )
            # save_cache 自动补 _meta 且不污染入参
            with open(cache_file, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["_meta"]["book_name"], "测试书")

    def test_hash_mismatch_discards_cache_and_does_not_pollute_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            chapters = [{"id": "c1", "text": "已经被修改过的正文"}]
            old = {"id": "c1", "text": "旧正文内容"}
            cache = {
                "stage": "A",
                "inferred_category": "奇幻",
                "protagonist_names": ["甲"],
                "data": [self._cache_item(old, summary="旧缓存摘要" * 10)],
            }
            cache_file = os.path.join(tmp, "a_cache.json")
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            stage = self._make_stage(tmp, cache_file)
            llm_resp = json.dumps(
                {
                    "chapter_summary": "新生成摘要" * 20,
                    "character_state": {"甲": "新状态"},
                    "key_events": [],
                    "scene_transitions": {},
                    "information_flow": {"new_info": []},
                    "emotion_arc": "",
                    "time_progression": "",
                },
                ensure_ascii=False,
            )
            with patch(
                "stages.stage_a.ollama_chat", return_value=llm_resp
            ) as mocked:
                processed, _, _ = stage.run(chapters)
            self.assertEqual(mocked.call_count, 1)
            self.assertTrue(processed[0]["summary"].startswith("新生成摘要"))
            self.assertNotIn("summary", chapters[0])

    def test_empty_cache_with_empty_chapters_no_index_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = os.path.join(tmp, "a_cache.json")
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump({"stage": "A", "data": []}, f)
            stage = self._make_stage(tmp, cache_file)
            with patch(
                "stages.stage_a.ollama_chat", side_effect=AssertionError("不应调用LLM")
            ):
                processed, cat, protagonists = stage.run([])
            self.assertEqual(processed, [])
            self.assertEqual(cat, "玄幻")
            self.assertEqual(protagonists, set())

    def test_insert_does_not_overwrite_valid_summary_with_empty(self):
        c = self.cursor
        c.execute(
            "INSERT INTO plot_arcs (chapter_id, book_name, category, summary, character_state_json) "
            "VALUES (?,?,?,?,?)",
            ("c1", "测试书", "玄幻", "旧有效摘要", "{}"),
        )
        c.execute(
            "INSERT INTO plot_arcs (chapter_id, book_name, category, summary, character_state_json) "
            "VALUES (?,?,?,?,?)",
            ("c2", "测试书", "玄幻", "", "{}"),
        )
        self.db.commit()
        stage = object.__new__(StageA)
        stage.book_name = "测试书"
        stage.category = "玄幻"
        stage.db = self.db
        stage.graph = FakeGraph()
        stats = stage.insert(
            (
                [
                    {"id": "c1", "summary": "", "character_state": {}},
                    {"id": "c2", "summary": "新的有效摘要", "character_state": {}},
                ],
                "玄幻",
                set(),
            )
        )
        rows = dict(
            c.execute(
                "SELECT chapter_id, summary FROM plot_arcs WHERE book_name='测试书'"
            ).fetchall()
        )
        self.assertEqual(rows["c1"], "旧有效摘要")
        self.assertEqual(rows["c2"], "新的有效摘要")
        self.assertEqual(stats["plot_arcs"], 1)

    def test_insert_same_chapter_id_in_two_books_coexists_and_graph_nodes_differ(self):
        graph = FakeGraph()
        c = self.cursor
        for book, summary in (("书A", "A摘要" * 15), ("书B", "B摘要" * 15)):
            stage = object.__new__(StageA)
            stage.book_name = book
            stage.category = "玄幻"
            stage.db = self.db
            stage.graph = graph
            stats = stage.insert(
                (
                    [
                        {
                            "id": "第1章",
                            "summary": summary,
                            "character_state": {"主角": "状态"},
                        }
                    ],
                    "玄幻",
                    set(),
                )
            )
            self.assertEqual(stats["plot_arcs"], 1)
        rows = c.execute(
            "SELECT book_name, summary FROM plot_arcs WHERE chapter_id='第1章' ORDER BY book_name"
        ).fetchall()
        self.assertEqual([r[0] for r in rows], ["书A", "书B"])
        self.assertTrue(rows[0][1].startswith("A摘要"))
        self.assertTrue(rows[1][1].startswith("B摘要"))
        self.assertIn("chap:书A:第1章", graph.g.nodes)
        self.assertIn("chap:书B:第1章", graph.g.nodes)


class TestNovelAnalyzerLayers(unittest.TestCase):
    def setUp(self):
        # 关键隔离：run_layer_* 会通过 mark_stage_complete -> save_manifest 写进度文件，
        # 必须把 MANIFEST_FILE 指向临时目录，不能覆盖真实 novel_kb/process_manifest.json。
        from core import utils as core_utils

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._manifest_patch = patch(
            "core.utils.MANIFEST_FILE",
            os.path.join(self._tmp.name, "process_manifest.json"),
        )
        self._manifest_patch.start()
        self.addCleanup(self._manifest_patch.stop)
        self.assertNotEqual(core_utils.MANIFEST_FILE, os.path.join(ROOT, "novel_kb", "process_manifest.json"))

    def test_layer1_uses_valid_cache_with_key_events_and_scene_transitions(self):
        import novel_analyzer

        chapters = [{"id": "c1", "text": "正文"}]
        cache = {
            "stage": "A",
            "inferred_category": "奇幻",
            "protagonist_names": ["甲"],
            "data": [
                {
                    "id": "c1",
                    "text_hash": hashlib.md5("正文".encode()).hexdigest(),
                    "summary": "缓存摘要" * 15,
                    "character_state": {"甲": "状态"},
                    "key_events": [{"event": "e"}],
                    "scene_transitions": {"count": 2},
                    "information_flow": {},
                    "emotion_arc": "a",
                    "time_progression": "b",
                }
            ],
        }

        created = []

        class FakeStageA:
            def __init__(self, book_name, category):
                self.ran = False
                created.append(self)

            def load_cache(self):
                return cache

            def run(self, chaps):
                raise AssertionError("缓存有效时不应重跑 Stage A")

        manifest = {
            "book_progress": {"测试书": {"stage_status": {"A": "complete"}}}
        }
        with patch("stages.stage_a.StageA", FakeStageA):
            res_chaps, cat, protagonists = novel_analyzer.run_layer_1(
                "测试书", "玄幻", chapters, manifest
            )
        self.assertFalse(created[0].ran)
        self.assertEqual(cat, "奇幻")
        self.assertEqual(protagonists, {"甲"})
        self.assertEqual(res_chaps[0]["key_events"], [{"event": "e"}])
        self.assertEqual(res_chaps[0]["scene_transitions"], {"count": 2})

    def test_layer1_reruns_on_hash_mismatch_and_handles_blocking_flag(self):
        import novel_analyzer

        chapters = [{"id": "c1", "text": "新正文"}]
        cache = {
            "stage": "A",
            "data": [
                {
                    "id": "c1",
                    "text_hash": hashlib.md5("旧正文".encode()).hexdigest(),
                    "summary": "旧摘要" * 20,
                }
            ],
        }
        created = []

        class FakeStageA:
            def __init__(self, book_name, category):
                self.ran = False
                created.append(self)
                self.quality_result = True

            def load_cache(self):
                return cache

            def run(self, chaps):
                self.ran = True
                return (
                    [dict(c, summary="新摘要" * 20) for c in chaps],
                    "玄幻",
                    {"甲"},
                )

            def insert(self, results):
                return {"plot_arcs": 1}

            def run_quality_check(self, results):
                return self.quality_result

        manifest = {
            "book_progress": {"测试书": {"stage_status": {"A": "complete"}}}
        }
        with patch("stages.stage_a.StageA", FakeStageA):
            res, _, _ = novel_analyzer.run_layer_1("测试书", "玄幻", chapters, manifest)
        self.assertEqual(len(created), 2)  # 先读缓存校验，失败后再建实例重跑
        self.assertFalse(created[0].ran)
        self.assertTrue(created[-1].ran)
        self.assertTrue(res[0]["summary"].startswith("新摘要"))
        self.assertEqual(
            manifest["book_progress"]["测试书"]["stage_status"]["A"], "complete"
        )

        # 阻断开关开启时质量失败会将 Stage 标记为 failed 并抛错
        created.clear()
        manifest2 = {"book_progress": {"测试书": {"stage_status": {}}}}

        class FailingStageA(FakeStageA):
            def __init__(self, book_name, category):
                super().__init__(book_name, category)
                self.quality_result = False

            def load_cache(self):
                return None

        with patch("stages.stage_a.StageA", FailingStageA):
            with self.assertRaises(RuntimeError):
                novel_analyzer.run_layer_1("测试书", "玄幻", chapters, manifest2)
        self.assertTrue(
            manifest2["book_progress"]["测试书"]["stage_status"]["A"].startswith(
                "failed"
            )
        )

    def test_layer2_passes_actual_inputs_to_each_stage(self):
        import novel_analyzer

        records = {}

        class RecordingStage:
            def __init__(self, key):
                self.key = key

            def run(self, data):
                records[self.key] = data
                return {"ok": True}

            def insert(self, result):
                return {}

            def run_quality_check(self, result):
                return True

        stage_a_res = [
            {"id": "c1", "text": "正文", "summary": "摘要" * 30}
        ]
        manifest = {"book_progress": {"测试书": {"stage_status": {}}}}
        with patch(
            "stages.stage_i.StageI", side_effect=lambda *a, **k: RecordingStage("I")
        ), patch(
            "stages.stage_b.StageB", side_effect=lambda *a, **k: RecordingStage("B")
        ), patch(
            "stages.stage_c.StageC", side_effect=lambda *a, **k: RecordingStage("C")
        ), patch(
            "stages.stage_d.StageD", side_effect=lambda *a, **k: RecordingStage("D")
        ):
            novel_analyzer.run_layer_2(
                "测试书", "玄幻", "作者", stage_a_res, manifest
            )

        self.assertEqual(set(records.keys()), {"I", "B", "C", "D"})
        # Stage I 只拿 id+text，不携带摘要
        self.assertEqual(records["I"], [{"id": "c1", "text": "正文"}])
        # B/C/D 实际拿到 stage_a_res 列表而不是字符串占位符
        for key in ("B", "C", "D"):
            self.assertIs(records[key], stage_a_res)
            self.assertIsInstance(records[key], list)
        status = manifest["book_progress"]["测试书"]["stage_status"]
        self.assertEqual(status, {"I": "complete", "B": "complete", "C": "complete", "D": "complete"})


# ===================== 7. Stage Q / Stage I / Stage O / Stage H / Stage N =====================


class TestStageQ(unittest.TestCase):
    def test_thresholds_include_o(self):
        self.assertIn("O", QualityChecker.CRITICAL_THRESHOLDS)

    def test_check_stage_b_uses_chapter_id_and_failure_rate(self):
        checker = QualityChecker()
        issues = checker.check_stage_b(
            "书", [{"chapter_id": "第1章", "narrative_skills": []}]
        )
        medium = [i for i in issues if i.severity == "medium"]
        self.assertEqual(medium[0].chapter_id, "第1章")
        critical = [i for i in issues if i.severity == "critical"]
        self.assertEqual(len(critical), 1)
        self.assertIn("失败率过高", critical[0].description)

        # 10 章仅 1 章缺失：10% <= 15% 不应报 critical
        results = [
            {"chapter_id": f"第{i}章", "narrative_skills": [{"skill_name": "x"}]}
            for i in range(1, 10)
        ] + [{"chapter_id": "第10章", "narrative_skills": []}]
        issues = checker.check_stage_b("书", results)
        self.assertEqual([i for i in issues if i.severity == "critical"], [])

    def test_check_stage_h_reports_missing_groups_and_passes_complete(self):
        checker = QualityChecker()
        issues = checker.run_check("H", "书", {})
        self.assertEqual(len(issues), 6)
        self.assertEqual({i.stage for i in issues}, {"H"})

        complete = {
            "plot_lines": [{}],
            "revelation_pacing": [{}],
            "emotion_transition_patterns": [{}],
            "information_management": [{}],
            "climax_buildup_chains": [{}],
            "conflict_escalation": [{}],
        }
        self.assertEqual(checker.run_check("H", "书", complete), [])


class TestStageI(unittest.TestCase):
    def _run(self, chapters):
        stage = object.__new__(StageI)
        stage.book_name = "测试书"
        return stage.run(chapters)["book_statistics"][0]

    def test_dialogue_regex_pairs_and_description_ratio(self):
        text = "他抬头看向远方，夜色沉沉。\n“快走！”她低声说道。"
        stats = self._run([{"text": text}])
        plain = _strip_whitespace(text)
        self.assertEqual(stats["total_words"], len(plain))
        dialogue_chars = _extract_dialogue_chars(text)
        self.assertEqual(dialogue_chars, 3)  # 快走！
        self.assertEqual(
            stats["dialogue_ratio"], round(dialogue_chars / len(plain), 4)
        )
        expected_desc = round(_count_description_chars(text) / len(plain), 4)
        self.assertEqual(stats["description_ratio"], expected_desc)
        # 描写占比不再是简单 1 - 对话占比（对白提示语被排除）
        self.assertNotEqual(
            stats["description_ratio"],
            round(1.0 - stats["dialogue_ratio"], 4),
        )

    def test_unclosed_quote_does_not_swallow_following_text(self):
        text = "“未闭合的引号\n下一段正文继续描写景物。"
        self.assertEqual(_extract_dialogue_chars(text), 0)
        stats = self._run([{"text": text}])
        self.assertEqual(stats["dialogue_ratio"], 0.0)
        self.assertGreater(stats["description_ratio"], 0)

    def test_ascii_and_corner_quotes(self):
        text = '「你好」他说。"Hello world"'
        self.assertEqual(_extract_dialogue_chars(text), 2 + 10)


class FakeGraphO:
    def __init__(self):
        self.nodes = {}
        self.edges = []

    def add_node(self, node_id, **attrs):
        self.nodes[node_id] = attrs

    def add_edge(self, source, target, **attrs):
        self.edges.append((source, target, attrs))


class TestStageO(_MemoryDBTestCase):
    def test_chapter_sort_key_supports_chinese_numerals(self):
        self.assertEqual(StageO._chapter_sort_key("第3章"), 3.0)
        self.assertEqual(StageO._chapter_sort_key("第十二章"), 12.0)
        self.assertEqual(StageO._chapter_sort_key("第十章"), 10.0)
        self.assertEqual(StageO._chapter_sort_key("第123章"), 123.0)
        self.assertEqual(StageO._chapter_sort_key(None), 9999.0)

    def test_normalize_characters_handles_string_and_list(self):
        self.assertEqual(
            StageO._normalize_characters("甲,乙 丙、丁"), ["甲", "乙", "丙", "丁"]
        )
        self.assertEqual(StageO._normalize_characters(["甲", None, " 乙 "]), ["甲", "乙"])
        self.assertEqual(StageO._normalize_characters(None), [])

    def test_insert_graph_nodes_use_unique_event_ids_and_chroma_doc_fixed(self):
        stage = object.__new__(StageO)
        stage.book_name = "书A"
        stage.category = "玄幻"
        stage.db = self.db
        chroma = type("C", (), {"upserts": []})()
        chroma.upsert_batch = lambda name, ids, docs, metas: chroma.upserts.append(
            (name, ids, docs, metas)
        )
        stage.chroma = chroma
        stage.graph = FakeGraphO()

        events = [
            {
                "id": "evtA1",
                "book_name": "书A",
                "chapter_id": "第1章",
                "event_name": "重逢",
                "event_summary": "二人重逢",
                "event_type": "转折",
                "characters_involved": "甲,乙 丙",
                "significance": "high",
            },
            {
                "id": "evtA2",
                "book_name": "书A",
                "chapter_id": "第2章",
                "event_name": "冲突",
                "event_summary": "爆发冲突",
                "event_type": "冲突爆发",
                "characters_involved": ["甲"],
                "significance": "medium",
            },
        ]
        edges = [
            {
                "id": "edge1",
                "book_name": "书A",
                "source_event_id": "evtA1",
                "target_event_id": "evtA2",
                "relation_type": "直接导致",
                "relation_detail": "重逢引发冲突",
            }
        ]
        stats = stage.insert({"story_events": events, "event_causal_edges": edges})
        self.assertEqual(stats, {"story_events": 2, "event_causal_edges": 1})
        self.assertIn("event:evtA1", stage.graph.nodes)
        self.assertIn("event:evtA2", stage.graph.nodes)
        self.assertEqual(
            stage.graph.edges[0][:2], ("event:evtA1", "event:evtA2")
        )
        event_doc = chroma.upserts[0][2][0]
        self.assertIn("角色:甲,乙,丙", event_doc)
        # 另一本书的同名事件节点不冲突
        stage.graph.add_node("event:evtB1", event_name="重逢")
        self.assertEqual(len(stage.graph.nodes), 3)


class TestStageH(_MemoryDBTestCase):
    def setUp(self):
        super().setUp()

    def test_insert_emotion_transition_patterns_with_original_example(self):
        stage = object.__new__(StageH)
        stage.book_name = "测试书"
        stage.category = "玄幻"
        stage.db = self.db
        stats = stage.insert(
            {
                "emotion_transition_patterns": [
                    {
                        "book_name": "测试书",
                        "transition_type": "信任到背叛",
                        "foreshadowing_method": "细节暗示",
                        "original_example": "原文示例片段",
                    }
                ]
            }
        )
        self.assertEqual(stats["emotion_transition_patterns"], 1)
        row = self.cursor.execute(
            "SELECT book_name, transition_type, foreshadowing_method, original_example "
            "FROM emotion_transition_patterns"
        ).fetchone()
        self.assertEqual(
            row, ("测试书", "信任到背叛", "细节暗示", "原文示例片段")
        )

    def test_plot_lines_log_uses_real_exception_value(self):
        source = Path(ROOT, "stages", "stage_h.py").read_text(encoding="utf-8")
        self.assertNotIn("{{e}}", source)
        self.assertIn("plot_lines提取失败: {e}", source)


class TestStageNFilterByBooks(_MemoryDBTestCase):
    def test_collect_scene_data_filters_book_names(self):
        c = self.cursor
        c.executemany(
            "INSERT INTO dialogue_samples (id, book_name, scene_type, original_text) "
            "VALUES (?,?,?,?)",
            [
                ("d1", "书A", "对话", "A的对话"),
                ("d2", "书B", "对话", "B的对话"),
            ],
        )
        self.db.commit()
        stage = object.__new__(StageN)
        stage.db = self.db
        data = stage._collect_scene_data(["对话"], book_names=["书B"])
        items = data["对话"]
        self.assertTrue(items)
        self.assertTrue(all(item["book_name"] == "书B" for item in items))
        self.assertEqual([i["text"] for i in items if i["type"] == "dialogue"], ["B的对话"])


# ===================== 8. BaseStage / 高级脚本 / Chroma / Graph =====================


class _ConcreteStage(BaseStage):
    """用于测试 BaseStage 通用能力的最小具体子类。"""

    def run(self, *args, **kwargs):
        return {}, "", set()

    def insert(self, *args, **kwargs):
        return {}


class TestBaseStageHelpers(unittest.TestCase):
    def _stage(self, tmp, stage_name="B"):
        stage = object.__new__(_ConcreteStage)
        stage.stage_name = stage_name
        stage.book_name = "测试书"
        stage.cache_file = os.path.join(tmp, "cache.json")
        stage.logger = logging.getLogger("stages.base")
        return stage

    def test_save_cache_does_not_mutate_input_and_adds_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = self._stage(tmp)
            payload = {"data": [{"id": "c1"}]}
            stage.save_cache(payload)
            self.assertNotIn("_meta", payload)
            with open(stage.cache_file, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["data"], [{"id": "c1"}])
            self.assertEqual(saved["_meta"]["book_name"], "测试书")

    def test_run_parallel_merges_existing_cache_and_logs_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = self._stage(tmp)
            with open(stage.cache_file, "w", encoding="utf-8") as f:
                json.dump({"data": [{"id": "old", "v": 1}]}, f)
            items = [{"id": "new"}]
            success, fails = stage.run_parallel(
                items,
                lambda item: {"id": item["id"], "v": 2},
                max_workers=1,
                save_interval=10,
            )
            self.assertEqual(fails, [])
            self.assertEqual(success, [{"id": "new", "v": 2}])
            with open(stage.cache_file, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(
                {item["id"] for item in saved["data"]}, {"old", "new"}
            )
            self.assertEqual(saved["_meta"]["book_name"], "测试书")

            # 失败时记录完整堆栈
            def boom(item):
                raise ValueError("炸了")

            with self.assertLogs("stages.base", level="ERROR") as cm:
                succ2, fails2 = stage.run_parallel(
                    [{"id": "x"}], boom, max_workers=1, save_interval=10
                )
            self.assertEqual(succ2, [])
            self.assertEqual(fails2[0][0], 0)
            self.assertIn("Traceback", "\n".join(cm.output))

    def test_quality_blocking_is_opt_in(self):
        stage = object.__new__(_ConcreteStage)
        stage.stage_name = "A"
        stage.book_name = "测试书"
        stage.logger = logging.getLogger("stages.base")

        class FakeChecker:
            def run_check(self, stage_name, book_name, results):
                return [QualityIssue("A", "测试书", "critical", description="x")]

            def save_issues(self, issues):
                pass

            def should_warn(self, issues):
                return True

        with patch("stages.base.get_quality_checker", return_value=FakeChecker()):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NOVEL_KB_QUALITY_BLOCK", None)
                self.assertTrue(stage.run_quality_check([{}]))
            with patch.dict(os.environ, {"NOVEL_KB_QUALITY_BLOCK": "1"}):
                self.assertFalse(stage.run_quality_check([{}]))


class TestRunAdvancedStagesIncremental(unittest.TestCase):
    def test_compute_new_books_detects_replaced_books(self):
        import run_advanced_stages as ras

        self.assertEqual(
            ras.compute_new_books(
                {"last_advanced_run_books": ["A", "B"]}, {"B", "C"}
            ),
            ["C"],
        )
        # 数量不变但书被替换，旧的数量差逻辑会漏掉
        self.assertEqual(
            ras.compute_new_books(
                {"last_advanced_run_books": ["A", "B"]}, {"A", "C"}
            ),
            ["C"],
        )
        self.assertEqual(
            ras.compute_new_books(
                {"last_advanced_run_book_count": 2}, {"A", "B"}
            ),
            [],
        )
        self.assertEqual(
            ras.compute_new_books(
                {"last_advanced_run_book_count": 1}, {"A", "B"}
            ),
            ["A", "B"],
        )
        source = Path(ROOT, "run_advanced_stages.py").read_text(encoding="utf-8")
        self.assertNotIn('"GR"', source)


class TestChromaManagerResetAndUnload(unittest.TestCase):
    class FakeClient:
        def __init__(self, fail_delete=()):
            self.fail_delete = set(fail_delete)
            self.deleted = []
            self.created = []

        def delete_collection(self, name):
            self.deleted.append(name)
            if name in self.fail_delete:
                raise ValueError("not found")

        def get_or_create_collection(self, name, embedding_function=None):
            self.created.append((name, embedding_function))
            return object()

    def _manager(self, client, embedding_fn):
        mgr = object.__new__(chroma_client_mod.ChromaManager)
        mgr.collections = {}
        mgr.client = client
        mgr._embedding_fn = None
        mgr.chroma_path = ":memory:"
        mgr._get_embedding_function = lambda: embedding_fn
        return mgr

    def test_reset_deletes_each_collection_once_and_keeps_embedding(self):
        client = self.FakeClient(fail_delete={next(iter(chroma_client_mod.ChromaManager.COLLECTIONS))})
        fake_embed = object()
        mgr = self._manager(client, fake_embed)
        with redirect_stdout(io.StringIO()):
            mgr.init_collections(reset=True)
        keys = list(chroma_client_mod.ChromaManager.COLLECTIONS.keys())
        self.assertEqual(client.deleted, keys)  # 每个集合只删一次，失败被忽略
        self.assertEqual([k for k, _ in client.created], keys)
        self.assertTrue(all(fn is fake_embed for _, fn in client.created))
        self.assertEqual(set(mgr.collections.keys()), set(keys))

    def test_missing_embedding_raises_instead_of_default_fallback(self):
        client = self.FakeClient()
        mgr = self._manager(client, None)
        with self.assertRaises(RuntimeError):
            mgr.init_collections()
        self.assertEqual(client.created, [])

    def test_unload_clears_collections_and_embedding_ref(self):
        mgr = self._manager(self.FakeClient(), None)
        mgr.collections = {"x": object()}
        mgr._embedding_fn = object()
        mgr.unload_embedding_model()
        self.assertEqual(mgr.collections, {})
        self.assertIsNone(mgr._embedding_fn)


class TestGraphPersistence(unittest.TestCase):
    def test_corrupt_graph_is_backed_up_not_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "graph.graphml")
            Path(path).write_text("not valid graphml", encoding="utf-8")
            gm = GraphManager(path)
            g = gm.load()
            self.assertEqual(len(g.nodes), 0)
            self.assertFalse(os.path.exists(path))
            backups = list(Path(tmp).glob("graph.graphml.corrupt-*.bak"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "not valid graphml")

    def test_save_is_atomic_and_failure_keeps_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "graph.graphml")
            gm = GraphManager(path)
            g = gm.load()
            g.add_node("n1", name="甲")
            gm.save()
            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            before = Path(path).read_bytes()
            self.assertIn("n1", GraphManager(path).load().nodes)

            with patch("core.graph.nx.write_graphml", side_effect=OSError("disk full")):
                gm.save()
            self.assertEqual(Path(path).read_bytes(), before)
            self.assertFalse(os.path.exists(path + ".tmp"))


# ===================== 9. 低风险项 =====================


class TestSettingsAndApiHardening(unittest.TestCase):
    def test_get_model_config_rejects_unknown_stage(self):
        self.assertEqual(get_model_config("a")["model"], get_model_config("A")["model"])
        with self.assertRaises(KeyError):
            get_model_config("UNKNOWN")

    def test_import_does_not_write_log_files_in_repo(self):
        # 模块已 import，仅检查 import 阶段没有在仓库根目录生成日志文件
        import novel_analyzer  # noqa: F401
        import run_advanced_stages  # noqa: F401

        self.assertFalse(os.path.exists(os.path.join(ROOT, "advanced_stages.log")))
        self.assertFalse(os.path.exists(os.path.join(ROOT, "novel_analyzer.log")))

    def test_cors_origins_and_optional_api_key(self):
        from fastapi.testclient import TestClient
        from api.main import _load_cors_origins, app

        with patch.dict(os.environ, {"NOVEL_KB_CORS_ORIGINS": "http://a.com, http://b.com"}):
            self.assertEqual(_load_cors_origins(), ["http://a.com", "http://b.com"])

        client = TestClient(app)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOVEL_KB_API_KEY", None)
            self.assertEqual(client.get("/health").status_code, 200)
        with patch.dict(os.environ, {"NOVEL_KB_API_KEY": "s3cret"}):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/api/plot/subplots").status_code, 401)
            # 带正确 key 通过鉴权（访问不存在的路径得到 404 而非 401）
            resp = client.get("/nonexistent-path", headers={"X-API-Key": "s3cret"})
            self.assertEqual(resp.status_code, 404)
            # CORS 预检 OPTIONS 不带 API Key 也必须放行，否则浏览器跨域请求全部失败
            preflight = client.options(
                "/api/plot/subplots",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertEqual(
                preflight.headers.get("access-control-allow-origin"),
                "http://localhost:5173",
            )


if __name__ == "__main__":
    unittest.main()
