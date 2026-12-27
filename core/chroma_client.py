"""
ChromaDB 向量数据库管理模块
封装 ChromaDB 的初始化、集合管理、向量操作
使用 bge-m3 中文优化 embedding 模型替代默认英文模型
"""

import os

# 🌟 核心修复：强制开启离线模式，禁止 ChromaDB 加载模型时偷偷联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import chromadb
import logging
import threading
from typing import Optional, List, Dict, Any
from config.settings import (
    CHROMA_PATH,
    CHROMA_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
)

logger = logging.getLogger(__name__)


class ChromaManager:
    """ChromaDB 向量数据库管理器"""

    # 集合定义
    COLLECTIONS = {
        # Stage B: 写作技法
        "novel_skills": "写作技法向量库",
        # Stage C: 感官映射与经典摘录
        "sensory_details": "感官映射向量库",
        "classic_excerpts": "经典文风段落向量库",
        # Stage D: 世界观与人物
        "world_settings_kb": "世界观矩阵向量库",
        "character_profiles_kb": "人物静态底色向量库",
        # Stage E: 宏观大纲
        "macro_outlines_kb": "宏观卷大纲向量库",
        # Stage F: 样本库
        "dialogue_samples_kb": "对话样本向量库",
        "description_samples_kb": "描写样本向量库",
        "transition_samples_kb": "转场样本向量库",
        "action_scene_samples_kb": "动作场景样本向量库",
        "climax_excerpts_kb": "高潮段落向量库",
        "memorable_quotes_kb": "金句名句向量库",
        # Stage G: 人物深度特征
        "character_speech_style_kb": "人物语言风格向量库",
        # Stage N: 技法组合
        "technique_combinations_kb": "技法组合模板向量库",

        # Stage O: 事件因果图谱
        "story_events_kb": "关键事件向量库",
        "event_causal_edges_kb": "事件因果关系向量库",
        # Stage H: 全书宏观分析
    }

    def __init__(self, chroma_path: Optional[str] = None):
        """初始化 ChromaDB 客户端"""
        self.chroma_path = chroma_path or CHROMA_PATH
        self.client: Optional[chromadb.PersistentClient] = None
        self.collections: Dict[str, Any] = {}
        self._embedding_fn = None  # 延迟加载 embedding 模型

    def _get_embedding_function(self):
        """
        延迟加载 bge-m3 embedding 函数
        使用延迟加载策略：只在首次调用时加载模型到显存，
        配合 VRAMManager 实现与 LLM 推理的分时复用
        """
        if self._embedding_fn is None:
            try:
                from chromadb.utils.embedding_functions import (
                    SentenceTransformerEmbeddingFunction,
                )

                logger.info(
                    f"正在加载 embedding 模型: {EMBEDDING_MODEL_NAME} (device={EMBEDDING_DEVICE})"
                )
                self._embedding_fn = SentenceTransformerEmbeddingFunction(
                    model_name=EMBEDDING_MODEL_NAME,
                    device=EMBEDDING_DEVICE,
                )
                logger.info(f"Embedding 模型加载成功: {EMBEDDING_MODEL_NAME}")
            except Exception as e:
                logger.warning(
                    f"bge-m3 加载失败 ({e})，降级使用 ChromaDB 默认 embedding（英文，中文检索质量会下降）"
                )
                self._embedding_fn = None  # 降级为 None，让 ChromaDB 用默认
        return self._embedding_fn

    def connect(self) -> chromadb.PersistentClient:
        """建立 ChromaDB 连接"""
        if self.client is None:
            self.client = chromadb.PersistentClient(path=self.chroma_path)
        return self.client

    def init_collections(self, reset: bool = False):
        """
        初始化所有集合

        Args:
            reset: 是否清空并重建所有集合（当切换 embedding 模型时必须设为 True，
                   因为旧向量数据与新模型不兼容）
        """
        client = self.connect()
        embedding_fn = self._get_embedding_function()
        if embedding_fn is None:
            # 不再静默降级为默认英文 embedding：向量维度/语义空间与 bge-m3 不一致，
            # 混用会导致查询报维度错误或检索结果失真。
            raise RuntimeError(
                "Embedding 模型加载失败，无法初始化 ChromaDB 集合；"
                "请检查 EMBEDDING_MODEL_NAME / 模型文件后重试"
            )

        if reset:
            self.collections.clear()
            print(
                "WARNING: 正在清空并重建所有 ChromaDB 集合（embedding 模型已更换，旧向量数据不兼容）"
            )

        print("正在初始化 ChromaDB 向量库...")

        for collection_name, description in self.COLLECTIONS.items():
            try:
                if reset:
                    # 集合可能尚不存在：删除失败直接忽略，避免重复删除或中断初始化
                    try:
                        client.delete_collection(name=collection_name)
                    except Exception:
                        pass

                self.collections[collection_name] = client.get_or_create_collection(
                    name=collection_name,
                    embedding_function=embedding_fn,
                )

                logger.debug(f"集合 [{collection_name}] 初始化成功: {description}")
            except Exception as e:
                # 不再降级为默认 embedding，避免同一库内混用不同向量模型
                logger.error(f"集合 [{collection_name}] 初始化失败: {e}")

        print(f"ChromaDB 初始化完毕，共 {len(self.collections)} 个集合。")

    def get_collection(self, name: str):
        """获取指定集合（unload 后首次访问会按需重新初始化）"""
        if name not in self.collections:
            if self.client is not None:
                self.init_collections()
            if name not in self.collections:
                raise ValueError(f"集合 [{name}] 不存在，请先调用 init_collections()")
        return self.collections[name]

    def upsert_batch(
        self,
        collection_name: str,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ):
        """批量写入向量数据"""
        # 批次内去重：相同 ID 只保留第一条
        if ids:
            seen = set()
            unique_ids, unique_docs, unique_metas = [], [], []
            for j, doc_id in enumerate(ids):
                if doc_id not in seen:
                    seen.add(doc_id)
                    unique_ids.append(doc_id)
                    unique_docs.append(documents[j])
                    unique_metas.append(metadatas[j])
            ids, documents, metadatas = unique_ids, unique_docs, unique_metas

        collection = self.get_collection(collection_name)

        # 分批写入，避免内存峰值
        for i in range(0, len(ids), CHROMA_BATCH_SIZE):
            batch_ids = ids[i : i + CHROMA_BATCH_SIZE]
            batch_docs = documents[i : i + CHROMA_BATCH_SIZE]
            batch_metas = metadatas[i : i + CHROMA_BATCH_SIZE]

            try:
                collection.upsert(
                    ids=batch_ids,
                    documents=batch_docs,
                    metadatas=batch_metas,
                )
            except Exception as e:
                # 重试：ChromaDB PersistentClient 在并发写入时可能因锁冲突失败
                import time as _time
                for retry in range(3):
                    _time.sleep(0.5 * (2 ** retry))
                    try:
                        collection.upsert(
                            ids=batch_ids,
                            documents=batch_docs,
                            metadatas=batch_metas,
                        )
                        logger.warning(f"ChromaDB 批量写入 {collection_name} 重试 {retry+1} 次后成功")
                        break
                    except Exception:
                        if retry == 2:
                            logger.error(f"ChromaDB 批量写入失败 (重试3次): {e}")
                            raise

    def query(
        self,
        collection_name: str,
        query_texts: List[str],
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """查询向量数据"""
        collection = self.get_collection(collection_name)

        try:
            results = collection.query(
                query_texts=query_texts,
                n_results=n_results,
                where=where,
            )
            return results
        except Exception as e:
            logger.error(f"ChromaDB 查询失败: {e}")
            return {"ids": [], "documents": [], "metadatas": []}

    def count(self, collection_name: str) -> int:
        """统计集合中的文档数量"""
        collection = self.get_collection(collection_name)
        return collection.count()

    def unload_embedding_model(self):
        """
        卸载 embedding 模型释放显存
        配合 VRAMManager 实现分时复用：
        - 批量写入完成后调用此方法释放显存
        - 下次查询时会重新加载
        """
        if self._embedding_fn is not None:
            try:
                # 先断开 collection 持有的 embedding_function 引用，再释放模型
                self.collections.clear()
                embedding_fn = self._embedding_fn
                self._embedding_fn = None  # 先置空，断开引用
                del embedding_fn
                import gc

                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                logger.info("Embedding 模型已卸载，显存已释放")
            except Exception as e:
                logger.warning(f"卸载 embedding 模型时出错: {e}")
                self._embedding_fn = None


# 全局 ChromaDB 管理器实例
_global_chroma_manager: Optional[ChromaManager] = None
_chroma_manager_lock = threading.Lock()


def get_chroma_manager() -> ChromaManager:
    """获取全局 ChromaDB 管理器实例（线程安全）"""
    global _global_chroma_manager
    if _global_chroma_manager is None:
        with _chroma_manager_lock:
            # 双重检查锁定
            if _global_chroma_manager is None:
                _global_chroma_manager = ChromaManager()
    return _global_chroma_manager
