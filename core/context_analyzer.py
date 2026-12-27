"""
上下文分析模块
用 LLM 分析创作上下文，识别当前场景类型
输出结构化的"场景标签"，并映射到知识库查询策略
"""
import logging
import threading
from typing import Dict, Any, List, Optional
from core.ollama_client import ollama_chat, safe_parse_json

logger = logging.getLogger(__name__)


class ContextAnalyzer:
    """上下文分析器"""

    # 创作阶段别名 -> 标准阶段名
    STAGE_ALIASES = {
        "世界观": "世界观设计",
        "世界观设定": "世界观设计",
        "人物": "人物设计",
        "角色设计": "人物设计",
        "人物塑造": "人物设计",
        "大纲": "大纲设计",
        "结构设计": "大纲设计",
        "正文": "正文写作",
        "正文创作": "正文写作",
        "写作": "正文写作",
        "修改": "修改打磨",
        "修改润色": "修改打磨",
        "打磨": "修改打磨",
    }
    STANDARD_STAGES = ("世界观设计", "人物设计", "大纲设计", "正文写作", "修改打磨")

    def __init__(self):
        pass

    @classmethod
    def _normalize_stage(cls, stage: Optional[str]) -> str:
        """把 None/别名/空字符串统一为标准创作阶段名；无法识别返回 ''。"""
        if not stage or not isinstance(stage, str):
            return ""
        stage = stage.strip()
        if not stage:
            return ""
        if stage in cls.STANDARD_STAGES:
            return stage
        if stage in cls.STAGE_ALIASES:
            return cls.STAGE_ALIASES[stage]
        for std in cls.STANDARD_STAGES:
            if std in stage:
                return std
        return ""

    @staticmethod
    def _normalize_key_elements(key_elements: Any) -> List[str]:
        """把 LLM 返回的 key_elements 归一化为字符串列表。"""
        if isinstance(key_elements, str):
            parts = [p.strip() for p in key_elements.replace("，", ",").split(",")]
            return [p for p in parts if p]
        if isinstance(key_elements, (list, tuple)):
            return [str(x).strip() for x in key_elements if x is not None and str(x).strip()]
        if key_elements is None:
            return []
        return [str(key_elements)]

    @classmethod
    def _join_key_elements(cls, key_elements: Any) -> str:
        return " ".join(cls._normalize_key_elements(key_elements))

    def analyze_context(
        self,
        context_text: str,
        creation_stage: str,
        genre: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        分析创作上下文，识别当前场景

        Args:
            context_text: 当前正在创作的内容片段
            creation_stage: 创作阶段（世界观设计/人物设计/大纲设计/正文写作/修改打磨）
            genre: 作品类型（可选）

        Returns:
            场景分析结果，包含场景标签和查询策略
        """
        logger.info(f"=== 上下文分析 (阶段: {creation_stage}) ===")

        # 1. 调用 LLM 识别场景类型
        prompt = self._build_scene_detection_prompt(context_text, creation_stage, genre)

        try:
            resp = ollama_chat(prompt, 0.2, "CTX")
            data = safe_parse_json(resp)
            if not data:
                logger.warning("⚠️ [上下文分析] LLM 返回解析失败，使用默认策略")
                return self._get_default_result(creation_stage)

            key_elements = self._normalize_key_elements(
                data.get("key_elements", [])
            )
            data["key_elements"] = key_elements
            # 2. 根据场景标签映射到查询策略
            query_strategy = self._map_to_query_strategy(data, creation_stage)

            result = {
                "detected_scene": data.get(
                    "scene_type", self._normalize_stage(creation_stage) or "未知"
                ),
                "detected_sub_type": data.get("sub_type", ""),
                "detected_mood": data.get("mood", ""),
                "key_elements": key_elements,
                "query_strategy": query_strategy,
            }

            logger.info(
                f"✅ [上下文分析] 识别场景: {result['detected_scene']} | "
                f"子类型: {result['detected_sub_type']} | "
                f"情绪: {result['detected_mood']}"
            )
            return result

        except Exception as exc:
            logger.error(f"❌ [上下文分析] 分析失败: {exc}")
            return self._get_default_result(creation_stage)

    def _build_scene_detection_prompt(
        self,
        context_text: str,
        creation_stage: str,
        genre: Optional[str],
    ) -> str:
        """构建场景识别 Prompt"""
        genre_text = f"\n【作品类型】{genre}" if genre else ""

        return f"""你是专业的创作场景识别专家。请分析以下创作内容，识别当前的创作场景类型、子类型、情绪氛围和关键元素。

【创作阶段】{creation_stage}
【创作内容】
{context_text[:500]}{genre_text}

请输出纯 JSON 格式：
{{
  "scene_type": "场景大类(世界观设计/人物设计/大纲设计/正文写作/修改打磨)",
  "sub_type": "场景子类型(如:力量体系设计/角色对话/打斗场景/感情线对话/环境描写/高潮铺垫等)",
  "mood": "情绪氛围(如:紧张/轻松/悲伤/热血/悬疑/浪漫等)",
  "key_elements": ["关键元素1", "关键元素2", "关键元素3"],
  "confidence": 8
}}
(⚠️核心要求：
1. scene_type 必须是创作阶段之一！
2. sub_type 必须具体，能指导知识库查询！
3. mood 必须能从文本中推断出来！
4. key_elements 必须是文本中出现的关键概念或元素！
5. confidence 是识别置信度 1-10！
6. 禁止使用反引号，必须输出合法JSON)"""

    def _map_to_query_strategy(
        self,
        scene_data: Dict[str, Any],
        creation_stage: str,
    ) -> Dict[str, Any]:
        """根据场景标签映射到知识库查询策略"""
        scene_type = scene_data.get("scene_type", "")
        sub_type = scene_data.get("sub_type", "")
        mood = scene_data.get("mood", "")
        key_elements = self._normalize_key_elements(
            scene_data.get("key_elements", [])
        )
        query_key = self._join_key_elements(key_elements)

        # creation_stage 可能为 None / 别名；缺失时回退到 LLM 识别出的 scene_type
        stage = self._normalize_stage(creation_stage) or self._normalize_stage(scene_type)

        strategy = {
            "excerpts": [],
            "techniques": [],
            "structure_tips": [],
            "common_mistakes": [],
        }

        # 根据创作阶段和子类型确定查询策略
        if stage == "世界观设计" or sub_type in ["力量体系设计", "社会结构设计", "地理设计"]:
            strategy["excerpts"].append({"table": "world_settings", "query": query_key})
            strategy["structure_tips"].append({"table": "cross_book_comparisons", "dimension": "世界观设计"})

        elif stage == "人物设计" or sub_type in ["角色对话", "人物塑造", "关系设计"]:
            strategy["excerpts"].append({"table": "dialogue_samples", "query": query_key})
            strategy["techniques"].append({"table": "character_speech_style", "query": query_key})
            strategy["structure_tips"].append({"table": "cross_book_comparisons", "dimension": "人物塑造"})
            strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "人物"})

        elif stage == "大纲设计" or sub_type in ["大纲设计", "结构设计", "情节编排"]:
            strategy["structure_tips"].append({"table": "macro_outlines", "query": query_key})
            strategy["techniques"].append({"table": "climax_buildup_chains", "query": query_key})
            strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "情节"})

        elif stage in ("正文写作", "修改打磨", "") :
            # stage 为空且未命中子类型时按通用正文写作处理
            # 根据子类型细分
            if sub_type in ["打斗场景", "动作场景", "战斗描写"]:
                strategy["excerpts"].append({"table": "action_scene_samples", "query": query_key})
                # 生产库 climax_excerpts.excerpt_type 的实际标签为“决战/生死抉择/逆转”等，没有“打斗”
                strategy["excerpts"].append({"table": "climax_excerpts", "type": "决战"})
                strategy["techniques"].append({"table": "technique_combinations", "scene_type": "打斗"})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "节奏"})

            elif sub_type in ["感情线对话", "暧昧对话", "情感对话"]:
                strategy["excerpts"].append({
                    "table": "dialogue_samples",
                    # 生产库没有“感情”标签，映射到实际存在的“告白/亲密”系列标签
                    "scene_type": ["告白", "亲密"],
                    "query": query_key,
                })
                strategy["techniques"].append({"table": "technique_combinations", "scene_type": "对话"})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "对话"})

            elif sub_type in ["环境描写", "氛围描写", "场景描写"]:
                strategy["excerpts"].append({"table": "description_samples", "query": query_key})
                strategy["techniques"].append({"table": "sensory_mappings", "query": mood})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "描写"})

            elif sub_type in ["高潮铺垫", "高潮场景", "决战", "揭秘"]:
                strategy["excerpts"].append({"table": "climax_excerpts", "query": query_key})
                strategy["techniques"].append({"table": "climax_buildup_chains", "query": query_key})
                strategy["techniques"].append({"table": "technique_combinations", "scene_type": "高潮"})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "节奏"})

            elif sub_type in ["悬疑场景", "推理场景", "线索揭露"]:
                strategy["techniques"].append({"table": "information_management", "query": query_key})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "情节"})

            else:
                # 通用正文写作策略
                strategy["excerpts"].append({"table": "dialogue_samples", "query": query_key})
                strategy["excerpts"].append({"table": "description_samples", "query": query_key})
                strategy["techniques"].append({"table": "skills", "query": query_key})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "对话"})
                strategy["common_mistakes"].append({"table": "common_mistakes", "dimension": "描写"})

        return strategy

    def _get_default_result(self, creation_stage: Optional[str]) -> Dict[str, Any]:
        """返回默认结果"""
        return {
            "detected_scene": self._normalize_stage(creation_stage) or "",
            "detected_sub_type": "",
            "detected_mood": "",
            "key_elements": [],
            "query_strategy": {
                "excerpts": [],
                "techniques": [],
                "structure_tips": [],
                "common_mistakes": [],
            },
        }


# 全局上下文分析器实例
_global_context_analyzer: Optional[ContextAnalyzer] = None
_context_analyzer_lock = threading.Lock()


def get_context_analyzer() -> ContextAnalyzer:
    """获取全局上下文分析器实例（线程安全）"""
    global _global_context_analyzer
    if _global_context_analyzer is None:
        with _context_analyzer_lock:
            if _global_context_analyzer is None:
                _global_context_analyzer = ContextAnalyzer()
    return _global_context_analyzer
