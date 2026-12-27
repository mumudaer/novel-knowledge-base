"""
Stage I: 纯统计模块（无需 LLM）
从原文和已有数据中计算量化指标：字数、对话占比、段落长度分布、节奏模式
"""
import re
import logging
import statistics
from typing import List, Dict, Any
from stages.base import BaseStage
from core.utils import generate_id

logger = logging.getLogger(__name__)

# 成对匹配各类引号（不再把开引号/闭引号混在同一字符类里，也不跨行 DOTALL 吞段）
_DIALOGUE_RE = re.compile(
    r"“([^”]*)”|「([^」]*)」|『([^』]*)』|‘([^’]*)’|\"([^\"]*)\""
)
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?…\n]+")
_PUNCT_STRIP_RE = re.compile(r"[，,；;：:、“”\"'‘’「」『』（）()—\-·.]+")
# 仅用于识别“某某说/道/问/答”这类对白提示语短句
_DIALOGUE_TAG_END_RE = re.compile(r"(说|道|问|答|喊|叫|笑|应|叹|想|吼|嘀咕|低语)$")


def _strip_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub("", text or "")


def _extract_dialogue_chars(text: str) -> int:
    """统计对话引号内的非空白字符数。"""
    total = 0
    for groups in _DIALOGUE_RE.findall(text or ""):
        content = next((g for g in groups if g), "")
        total += len(_strip_whitespace(content))
    return total


def _count_description_chars(text: str) -> int:
    """估算“描写/叙述”字符数：去掉对话引号内容与短对白提示语后的正文。"""
    narrative = _DIALOGUE_RE.sub("", text or "")
    count = 0
    for sentence in _SENTENCE_SPLIT_RE.split(narrative):
        cleaned = _PUNCT_STRIP_RE.sub("", _strip_whitespace(sentence))
        if len(cleaned) < 4:
            continue
        # 短句且以“说/道/问/答…”结尾的视为对白提示语，不计入描写
        if len(cleaned) <= 12 and _DIALOGUE_TAG_END_RE.search(cleaned):
            continue
        count += len(cleaned)
    return count


class StageI(BaseStage):
    """Stage I: 纯统计模块（无需 LLM）"""

    def __init__(self, book_name: str, category: str):
        super().__init__("I", book_name, category)

    def run(self, chapters: List[Dict], **kwargs) -> Dict[str, List[Dict]]:
        """
        执行 Stage I

        Args:
            chapters: 章节列表（包含 text 字段）

        Returns:
            包含 book_statistics 的字典
        """
        logger.info(f"=== 阶段九：纯统计模块 ({self.book_name}) ===")

        result = {"book_statistics": []}

        if not chapters:
            logger.warning("⚠️ [阶段I] 没有章节数据，跳过统计。")
            return result

        # 收集每章的字数
        chapter_word_counts = []
        total_dialogue_chars = 0
        total_description_chars = 0
        total_text_chars = 0
        all_paragraph_lengths = []

        for chap in chapters:
            text = chap.get("text", "") or ""
            plain_text = _strip_whitespace(text)
            chapter_word_counts.append(len(plain_text))
            total_text_chars += len(plain_text)

            # 统计对话字数（成对引号内的内容：中文“”「」『』‘’ + ASCII ""）
            dialogue_chars = _extract_dialogue_chars(text)
            total_dialogue_chars += dialogue_chars
            total_description_chars += _count_description_chars(text)

            # 统计段落长度（不计空白/换行）
            paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
            for para in paragraphs:
                all_paragraph_lengths.append(len(_strip_whitespace(para)))

        # 计算字数统计
        total_words = sum(chapter_word_counts)
        avg_chapter_words = int(statistics.mean(chapter_word_counts)) if chapter_word_counts else 0
        min_chapter_words = min(chapter_word_counts) if chapter_word_counts else 0
        max_chapter_words = max(chapter_word_counts) if chapter_word_counts else 0
        median_chapter_words = int(statistics.median(chapter_word_counts)) if chapter_word_counts else 0

        # 计算对话占比
        dialogue_ratio = round(total_dialogue_chars / total_text_chars, 4) if total_text_chars > 0 else 0.0

        # 计算描写占比（去掉对话与短对白提示语后的描写/叙述正文占比，而非简单 1 - 对话占比）
        description_ratio = (
            round(min(total_description_chars / total_text_chars, 1.0), 4)
            if total_text_chars > 0
            else 0.0
        )

        # 计算段落长度分布
        avg_paragraph_length = round(statistics.mean(all_paragraph_lengths), 2) if all_paragraph_lengths else 0.0

        # 段落长度分类：短（<50字）、中（50-150字）、长（>150字）
        short_para_count = sum(1 for length in all_paragraph_lengths if length < 50)
        medium_para_count = sum(1 for length in all_paragraph_lengths if 50 <= length <= 150)
        long_para_count = sum(1 for length in all_paragraph_lengths if length > 150)
        total_paras = len(all_paragraph_lengths)

        short_para_ratio = round(short_para_count / total_paras, 4) if total_paras > 0 else 0.0
        medium_para_ratio = round(medium_para_count / total_paras, 4) if total_paras > 0 else 0.0
        long_para_ratio = round(long_para_count / total_paras, 4) if total_paras > 0 else 0.0


        result["book_statistics"].append({
            "book_name": self.book_name,
            "total_words": total_words,
            "avg_chapter_words": avg_chapter_words,
            "min_chapter_words": min_chapter_words,
            "max_chapter_words": max_chapter_words,
            "median_chapter_words": median_chapter_words,
            "dialogue_ratio": dialogue_ratio,
            "description_ratio": description_ratio,
            "avg_paragraph_length": avg_paragraph_length,
            "short_para_ratio": short_para_ratio,
            "medium_para_ratio": medium_para_ratio,
            "long_para_ratio": long_para_ratio,
            
        })

        logger.info(
            f"✅ [阶段I战报] 总字数: {total_words} | "
            f"平均章节字数: {avg_chapter_words} | "
            f"对话占比: {dialogue_ratio:.2%} | "
            f"段落平均长度: {avg_paragraph_length} | "

        )
        return result

    def insert(self, results: Dict[str, List[Dict]]) -> Dict[str, int]:
        """将 Stage I 结果写入数据库"""
        cursor = self.db.connect().cursor()
        stats = {"book_statistics": 0}

        for bs in results.get("book_statistics", []):
            bs_id = generate_id(bs["book_name"], "statistics")
            cursor.execute(
                "INSERT OR REPLACE INTO book_statistics VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    bs_id, bs["book_name"],
                    bs["total_words"], bs["avg_chapter_words"],
                    bs["min_chapter_words"], bs["max_chapter_words"],
                    bs["median_chapter_words"],
                    bs["dialogue_ratio"], bs["description_ratio"],
                    bs["avg_paragraph_length"],
                    bs["short_para_ratio"], bs["medium_para_ratio"],
                    bs["long_para_ratio"],
                ),
            )
            stats["book_statistics"] += 1

        self.db.commit()
        logger.info(f"   ✅ [阶段I战报] 统计指标: {stats['book_statistics']}")
        return stats
