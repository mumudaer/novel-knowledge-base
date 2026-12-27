"""知识库检索 API 路由回归测试。

覆盖：
- 之前一批被删函数遗留的“悬空” @router 装饰器：清理后恢复
  POST /search/comprehensive、GET /search/by-book、POST /context-push，
  并下线依赖已移除表的旧别名（/search/style、/search/plot、
  /search/romance、/search/mystery、/search/progression、
  /search/genre-technique、/benchmarks/{dimension}）。
- 源码级扫描，避免 @router 装饰器再次错误地挂到下一个函数上。
- 用内存 SQLite + 假 Chroma / 假上下文分析器验证三个接口的返回结构。

这些测试不读写真实知识库（:memory: 数据库）。
"""
import io
import os
import pathlib
import re
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from api.routes import creative  # noqa: E402
from core.db import DatabaseManager  # noqa: E402


REMOVED_ALIASES = [
    "/search/style",
    "/search/plot",
    "/search/romance",
    "/search/mystery",
    "/search/progression",
    "/search/genre-technique",
    "/benchmarks/{dimension}",
]

RESTORED_ROUTES = {
    ("POST", "/search/comprehensive"): "search_comprehensive",
    ("GET", "/search/by-book"): "search_by_book",
    ("POST", "/context-push"): "context_aware_push",
}


def _route_table(router):
    table = {}
    for route in router.routes:
        for method in getattr(route, "methods", set()) or set():
            table[(method, route.path)] = route.endpoint.__name__
    return table


class TestRouteRegistration(unittest.TestCase):
    def test_restored_routes_are_bound_to_their_functions(self):
        table = _route_table(creative.router)
        for (method, path), func_name in RESTORED_ROUTES.items():
            self.assertIn((method, path), table, f"缺少路由 {method} {path}")
            self.assertEqual(
                table[(method, path)],
                func_name,
                f"{method} {path} 应绑定到 {func_name}，实际为 {table[(method, path)]}",
            )

    def test_removed_aliases_are_not_registered(self):
        table = _route_table(creative.router)
        for path in REMOVED_ALIASES:
            registered = [m for (m, p) in table if p == path]
            self.assertEqual(registered, [], f"旧别名 {path} 不应再注册: {registered}")

    def test_no_duplicate_method_and_path(self):
        router = creative.router
        keys = []
        for route in router.routes:
            for method in getattr(route, "methods", set()) or set():
                keys.append((method, route.path))
        self.assertEqual(len(keys), len(set(keys)), "存在重复的 method + path 路由")

    def test_app_mounts_restored_routes_under_kb_prefix(self):
        from api.main import app

        spec = app.openapi()
        paths = spec["paths"]
        self.assertIn("/api/kb/search/comprehensive", paths)
        self.assertIn("post", paths["/api/kb/search/comprehensive"])
        self.assertIn("/api/kb/search/by-book", paths)
        self.assertIn("get", paths["/api/kb/search/by-book"])
        self.assertIn("/api/kb/context-push", paths)
        self.assertIn("post", paths["/api/kb/context-push"])
        for removed in REMOVED_ALIASES:
            self.assertNotIn(f"/api/kb{removed}", paths)


class TestNoDanglingRouterDecorators(unittest.TestCase):
    def _find_issues(self, path: pathlib.Path):
        lines = path.read_text(encoding="utf-8").splitlines()
        issues = []
        i = 0
        while i < len(lines):
            if re.match(r"^\s*@router\.", lines[i]):
                start = i
                depth = 0
                j = i
                while j < len(lines):
                    depth += lines[j].count("(") - lines[j].count(")")
                    if depth <= 0:
                        break
                    j += 1
                k = j + 1
                while k < len(lines) and not lines[k].strip():
                    k += 1
                nxt = lines[k].strip() if k < len(lines) else "<EOF>"
                if not (nxt.startswith("@") or re.match(r"(async\s+)?def\s", nxt)):
                    issues.append(
                        f"{path.name}:{start + 1}: {lines[start].strip()} -> {nxt[:60]}"
                    )
                i = j + 1
            else:
                i += 1
        return issues

    def test_no_router_decorator_is_followed_by_non_definition(self):
        routes_dir = pathlib.Path(ROOT) / "api" / "routes"
        issues = []
        for path in sorted(routes_dir.glob("*.py")):
            issues.extend(self._find_issues(path))
        self.assertEqual(issues, [], "发现装饰器后面没有紧跟函数定义:\n" + "\n".join(issues))


class FakeChroma:
    """记录查询调用，按集合返回固定向量命中结果。"""

    def __init__(self, failing=(), empty=()):
        self.calls = []
        self.failing = set(failing)
        self.empty = set(empty)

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
        if collection_name in self.empty:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]]}
        return {
            "ids": [[f"{collection_name}-1"]],
            "documents": [[f"来自 {collection_name} 的样本"]],
            "metadatas": [[{"collection": collection_name}]],
        }


class _MemoryDBTestCase(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseManager(":memory:")
        with redirect_stdout(io.StringIO()):
            self.db.init_tables()
        self.cursor = self.db.connect().cursor()
        self.db_patch = patch.object(creative, "get_db_manager", return_value=self.db)
        self.db_patch.start()

    def tearDown(self):
        self.db_patch.stop()
        self.db.close()


class TestSearchComprehensive(_MemoryDBTestCase):
    def test_returns_dimension_results_and_logs_search(self):
        self.cursor.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m1", "测试书", "玄幻", 1, "少年成长", "家族冲突", "[]", "从弱到强"),
        )
        self.db.commit()
        # macro_outlines_kb 无命中时，plot 维度按 req.text 关键词回退结构化查询
        chroma = FakeChroma(empty={"macro_outlines_kb"})
        req = creative.ComprehensiveSearchRequest(
            text="少年在宗门中成长并面对家族冲突",
            dimensions=["world", "character", "style", "plot", "excerpt"],
            limit=3,
        )
        with patch.object(creative, "get_chroma_manager", return_value=chroma):
            result = creative.search_comprehensive(req)

        self.assertTrue(result["success"])
        data = result["data"]
        self.assertEqual(
            set(data.keys()), {"world", "character", "style", "plot", "excerpt"}
        )
        self.assertEqual(data["world"][0]["source"], "world_settings_kb")
        self.assertEqual(data["world"][0]["text"], "来自 world_settings_kb 的样本")
        self.assertEqual(len(data["style"]), 2)
        self.assertEqual(len(data["excerpt"]), 3)
        # plot 维度向量无命中后回退 macro_outlines，且文本里包含主题/冲突/弧光
        self.assertEqual(len(data["plot"]), 1)
        plot_item = data["plot"][0]
        self.assertEqual(plot_item["source"], "macro_outlines")
        self.assertIn("少年成长", plot_item["text"])
        self.assertIn("家族冲突", plot_item["text"])
        self.assertIn("从弱到强", plot_item["text"])
        self.assertEqual(plot_item["metadata"], {"book_name": "测试书"})

        total = sum(len(v) for v in data.values())
        self.assertEqual(result["total"], total)
        self.assertEqual(result["total"], 1 + 1 + 2 + 1 + 3)
        called_collections = [c["collection"] for c in chroma.calls]
        self.assertEqual(
            sorted(called_collections),
            sorted(
                [
                    "world_settings_kb",
                    "character_profiles_kb",
                    "macro_outlines_kb",
                    "dialogue_samples_kb",
                    "description_samples_kb",
                    "dialogue_samples_kb",
                    "description_samples_kb",
                    "transition_samples_kb",
                ]
            ),
        )
        self.assertTrue(all(c["query_texts"] == [req.text] for c in chroma.calls))
        self.assertTrue(all(c["n_results"] == 3 for c in chroma.calls))

        self.cursor.execute(
            "SELECT search_type, result_count FROM search_logs WHERE search_type='comprehensive'"
        )
        rows = self.cursor.fetchall()
        self.assertEqual(rows, [("comprehensive", total)])

    def test_chroma_failure_is_isolated_to_that_collection(self):
        self.cursor.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m1", "测试书", "玄幻", 1, "成长", "冲突", "[]", "弧光"),
        )
        self.db.commit()
        chroma = FakeChroma(failing={"world_settings_kb"})
        req = creative.ComprehensiveSearchRequest(
            text="任意文本", dimensions=["world", "plot"], limit=5
        )
        with patch.object(creative, "get_chroma_manager", return_value=chroma):
            result = creative.search_comprehensive(req)
        self.assertEqual(result["data"]["world"], [])
        self.assertEqual(len(result["data"]["plot"]), 1)
        self.assertEqual(result["total"], 1)

    def test_unknown_dimension_is_ignored(self):
        chroma = FakeChroma()
        req = creative.ComprehensiveSearchRequest(
            text="任意文本", dimensions=["not-a-dimension"], limit=5
        )
        with patch.object(creative, "get_chroma_manager", return_value=chroma):
            result = creative.search_comprehensive(req)
        self.assertEqual(result["data"], {})
        self.assertEqual(result["total"], 0)
        self.assertEqual(chroma.calls, [])


class TestSearchByBook(_MemoryDBTestCase):
    def _seed(self):
        c = self.cursor
        c.execute(
            "INSERT INTO book_metadata "
            "(id, book_name, author, category, total_chapters, total_words) "
            "VALUES (?,?,?,?,?,?)",
            ("b1", "测试书", "测试作者", "玄幻", 100, 500000),
        )
        c.execute(
            "INSERT INTO world_settings (id, book_name, module, entity) VALUES (?,?,?,?)",
            ("w1", "测试书", "力量体系", "灵力"),
        )
        c.execute(
            "INSERT INTO character_profiles (id, book_name, name, role_type) VALUES (?,?,?,?)",
            ("c1", "测试书", "林动", "主角"),
        )
        c.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m1", "测试书", "玄幻", 1, "成长", "家族冲突", "[]", "变强"),
        )
        c.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m2", "测试书", "玄幻", 2, "历练", "宗门冲突", "[]", "成熟"),
        )
        c.execute(
            "INSERT INTO plot_lines (id, book_name, line_type, theme) VALUES (?,?,?,?)",
            ("p1", "测试书", "main", "少年逆袭"),
        )
        c.execute(
            "INSERT INTO dialogue_samples (id, book_name) VALUES (?,?)",
            ("d1", "测试书"),
        )
        c.execute(
            "INSERT INTO description_samples (id, book_name) VALUES (?,?)",
            ("ds1", "测试书"),
        )
        c.execute(
            "INSERT INTO faction_networks (id, book_name, faction_a, faction_b, relation_type) "
            "VALUES (?,?,?,?,?)",
            ("f1", "测试书", "林家", "青阳宗", "敌对"),
        )
        c.execute(
            "INSERT INTO memorable_quotes (id, book_name) VALUES (?,?)",
            ("q1", "测试书"),
        )
        c.execute(
            "INSERT INTO skills (id, book_name, skill_name) VALUES (?,?,?)",
            ("s1", "测试书", "打脸"),
        )
        self.db.commit()

    def test_returns_overview_for_book(self):
        self._seed()
        result = creative.search_by_book("测试书")
        self.assertTrue(result["success"])
        overview = result["data"]
        self.assertEqual(overview["book_name"], "测试书")
        sections = overview["sections"]
        self.assertEqual(
            sections["metadata"],
            {
                "author": "测试作者",
                "category": "玄幻",
                "total_chapters": 100,
                "total_words": 500000,
            },
        )
        self.assertEqual(sections["world_settings"], [{"module": "力量体系", "entity": "灵力"}])
        self.assertEqual(sections["character_profiles"], [{"name": "林动", "role_type": "主角"}])
        self.assertEqual(len(sections["macro_outlines"]), 2)
        self.assertEqual(
            sections["macro_outlines"][0],
            {"volume_index": 1, "theme": "成长", "conflict": "家族冲突"},
        )
        self.assertEqual(sections["main_plot"], {"theme": "少年逆袭"})
        self.assertEqual(sections["volume_count"], 2)
        self.assertEqual(sections["plot_line_count"], 1)
        self.assertEqual(sections["dialogue_sample_count"], 1)
        self.assertEqual(sections["description_sample_count"], 1)
        self.assertEqual(sections["faction_network_count"], 1)
        self.assertEqual(sections["memorable_quote_count"], 1)
        self.assertEqual(sections["skill_count"], 1)
        self.assertEqual(
            sections["faction_networks"],
            [{"faction_a": "林家", "faction_b": "青阳宗", "relation_type": "敌对"}],
        )
        self.cursor.execute(
            "SELECT search_type FROM search_logs WHERE search_type='by_book'"
        )
        self.assertEqual(len(self.cursor.fetchall()), 1)

    def test_unknown_book_returns_empty_sections_without_error(self):
        result = creative.search_by_book("不存在的书")
        self.assertTrue(result["success"])
        sections = result["data"]["sections"]
        self.assertNotIn("metadata", sections)
        self.assertEqual(sections["world_settings"], [])
        self.assertEqual(sections["character_profiles"], [])
        self.assertEqual(sections["macro_outlines"], [])
        self.assertNotIn("main_plot", sections)
        self.assertEqual(sections["volume_count"], 0)
        self.assertEqual(sections["faction_networks"], [])


class FakeAnalyzer:
    def __init__(self, analysis):
        self.analysis = analysis
        self.calls = []

    def analyze_context(self, context_text, creation_stage=None, genre=None):
        self.calls.append((context_text, creation_stage, genre))
        return self.analysis


class TestContextAwarePush(_MemoryDBTestCase):
    def _seed(self):
        c = self.cursor
        c.execute(
            "INSERT INTO dialogue_samples (id, book_name, scene_type, original_text, subtext) "
            "VALUES (?,?,?,?,?)",
            ("d1", "测试书", "对话", "他握紧剑柄，低声说：走。", "隐忍"),
        )
        c.execute(
            "INSERT INTO description_samples (id, book_name, description_type, original_text, technique_analysis) "
            "VALUES (?,?,?,?,?)",
            ("ds1", "测试书", "环境", "月色如霜，杀意弥漫。", "以景衬情"),
        )
        c.execute(
            "INSERT INTO climax_excerpts (id, book_name, excerpt_type, original_text, technique_analysis) "
            "VALUES (?,?,?,?,?)",
            ("ce1", "测试书", "打斗", "刀光剑影，杀招频出。", "短句提速"),
        )
        c.execute(
            "INSERT INTO world_settings (id, book_name, module, entity, content) VALUES (?,?,?,?,?)",
            ("w1", "测试书", "宗门", "青云宗", "天下第一宗门"),
        )
        c.execute(
            "INSERT INTO skills (id, book_name, skill_name, analysis) VALUES (?,?,?,?)",
            ("s1", "测试书", "剑意描写", "用环境烘托剑意"),
        )
        c.execute(
            "INSERT INTO technique_combinations "
            "(id, scene_type, combo_name, technique_sequence_json, applicable_scenarios, benchmark_book) "
            "VALUES (?,?,?,?,?,?)",
            ("tc1", "打斗", "快慢结合", '["a","b"]', "战斗场景", "测试书"),
        )
        c.execute(
            "INSERT INTO macro_outlines "
            "(id, book_name, category, volume_index, theme, conflict, beats_json, arc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("m1", "测试书", "玄幻", 1, "成长", "家族冲突", "[]", "变强"),
        )
        c.execute(
            "INSERT INTO cross_book_comparisons "
            "(id, comparison_dimension, books_analyzed, common_patterns_json, best_practices) "
            "VALUES (?,?,?,?,?)",
            ("cb1", "节奏", '["A","B"]', '[{"p":1}]', "张弛有度"),
        )
        c.execute(
            "INSERT INTO common_mistakes "
            "(id, dimension, mistake_name, typical_manifestation, frequency, correction_direction) "
            "VALUES (?,?,?,?,?,?)",
            ("cm1", "节奏", "战斗拖沓", "打斗写三章仍未结束", 8, "压缩回合数"),
        )
        self.db.commit()

    def _analysis(self):
        return {
            "detected_scene": "战斗场景",
            "detected_sub_type": "打斗",
            "detected_mood": "紧张",
            "query_strategy": {
                "excerpts": [
                    {"table": "dialogue_samples", "query": "剑"},
                    {"table": "climax_excerpts", "type": "打斗"},
                    {"table": "world_settings", "query": "宗门"},
                    {"table": "romance_lines", "query": "爱情"},
                    {"table": "mystery_clues", "query": "线索"},
                ],
                "techniques": [
                    {"table": "skills", "query": "剑意"},
                    {"table": "technique_combinations", "scene_type": "打斗"},
                    {"table": "genre_specific_techniques", "query": "玄幻"},
                ],
                "structure_tips": [
                    {"table": "macro_outlines", "query": "成长"},
                    {"table": "cross_book_comparisons", "dimension": "节奏"},
                    {"table": "book_structure", "query": "成长"},
                ],
                "common_mistakes": [
                    {"table": "common_mistakes", "dimension": "节奏"},
                ],
            },
        }

    def test_returns_recommendations_and_skips_removed_tables(self):
        self._seed()
        fake_analyzer = FakeAnalyzer(self._analysis())
        req = creative.ContextPushRequest(
            context_text="主角在宗门大比中拔剑迎战强敌。",
            creation_stage="正文写作",
            genre="玄幻",
            project_name="测试项目",
        )
        with patch(
            "core.context_analyzer.get_context_analyzer", return_value=fake_analyzer
        ):
            result = creative.context_aware_push(req)

        self.assertTrue(result["success"])
        data = result["data"]
        self.assertEqual(data["detected_scene"], "战斗场景")
        self.assertEqual(data["detected_sub_type"], "打斗")
        self.assertEqual(data["detected_mood"], "紧张")
        self.assertEqual(
            fake_analyzer.calls,
            [(req.context_text, "正文写作", "玄幻")],
        )

        recommended = data["recommended"]
        self.assertEqual(
            set(recommended.keys()),
            {"excerpts", "techniques", "structure_tips", "common_mistakes"},
        )
        excerpt_types = {item["type"] for item in recommended["excerpts"]}
        self.assertIn("dialogue", excerpt_types)
        self.assertIn("climax", excerpt_types)
        self.assertIn("world", excerpt_types)
        dialogue = next(i for i in recommended["excerpts"] if i["type"] == "dialogue")
        self.assertEqual(dialogue["book_name"], "测试书")
        self.assertEqual(dialogue["scene_type"], "对话")

        technique_types = {item["type"] for item in recommended["techniques"]}
        self.assertEqual(technique_types, {"skill", "combo"})
        combo = next(i for i in recommended["techniques"] if i["type"] == "combo")
        self.assertEqual(combo["book_name"], "测试书")
        self.assertEqual(combo["sequence_count"], 2)

        structure_types = {item["type"] for item in recommended["structure_tips"]}
        self.assertEqual(structure_types, {"outline", "comparison"})
        comparison = next(
            i for i in recommended["structure_tips"] if i["type"] == "comparison"
        )
        self.assertEqual(comparison["books_count"], 2)
        self.assertEqual(comparison["patterns_count"], 1)

        self.assertEqual(len(recommended["common_mistakes"]), 1)
        self.assertEqual(recommended["common_mistakes"][0]["mistake_name"], "战斗拖沓")

        total = sum(len(v) for v in recommended.values())
        self.cursor.execute(
            "SELECT project_name, result_count FROM search_logs WHERE search_type='context_push'"
        )
        rows = self.cursor.fetchall()
        self.assertEqual(rows, [("测试项目", total)])

    def test_query_strategy_table_failure_does_not_break_other_categories(self):
        # 表不存在时 _query_table_generic 抛出的异常应被吞掉，其余类别照常返回
        self._seed()
        analysis = self._analysis()
        analysis["query_strategy"]["excerpts"].insert(
            0, {"table": "nonexistent_table", "query": "任意"}
        )
        fake_analyzer = FakeAnalyzer(analysis)
        req = creative.ContextPushRequest(context_text="任意上下文")
        with patch(
            "core.context_analyzer.get_context_analyzer", return_value=fake_analyzer
        ):
            result = creative.context_aware_push(req)
        recommended = result["data"]["recommended"]
        self.assertTrue(recommended["excerpts"])
        self.assertTrue(recommended["techniques"])
        self.assertTrue(recommended["structure_tips"])
        self.assertTrue(recommended["common_mistakes"])

    def test_empty_strategy_returns_empty_lists(self):
        fake_analyzer = FakeAnalyzer(
            {
                "detected_scene": "",
                "detected_sub_type": "",
                "detected_mood": "",
                "query_strategy": {},
            }
        )
        req = creative.ContextPushRequest(context_text="一段普通文本")
        with patch(
            "core.context_analyzer.get_context_analyzer", return_value=fake_analyzer
        ):
            result = creative.context_aware_push(req)
        self.assertEqual(
            result["data"]["recommended"],
            {
                "excerpts": [],
                "techniques": [],
                "structure_tips": [],
                "common_mistakes": [],
            },
        )


if __name__ == "__main__":
    unittest.main()
