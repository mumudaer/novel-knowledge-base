"""
样本库语义搜索接口
"""
import logging
from typing import Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel
from core.chroma_client import get_chroma_manager
from core.search_utils import hybrid_search, _build_chroma_where

logger = logging.getLogger(__name__)

router = APIRouter()


class SearchRequest(BaseModel):
    query: str
    book_name: Optional[str] = None
    category: Optional[str] = None
    scene_type: Optional[str] = None
    description_type: Optional[str] = None
    limit: int = 5


# 各集合实际拥有的过滤元数据键（不同集合的元数据 schema 不同）
_COMMON_KEYS = ("book_name",)


def _where_for(request: SearchRequest, supported_keys) -> Optional[dict]:
    """只为目标集合实际存在的元数据键构造 where，避免整条查询恒为空。"""
    filters = {}
    if request.book_name:
        filters["book_name"] = request.book_name
    if "category" in supported_keys and request.category:
        filters["category"] = request.category
    if "scene_type" in supported_keys and request.scene_type:
        filters["scene_type"] = request.scene_type
    if "description_type" in supported_keys and request.description_type:
        filters["description_type"] = request.description_type
    return _build_chroma_where(filters)


@router.post("/search")
def search_excerpts(request: SearchRequest):
    """
    语义搜索样本库
    支持搜索对话样本、描写样本、经典摘录
    """
    chroma = get_chroma_manager()

    # 搜索三个集合
    results = {"dialogue": [], "description": [], "excerpts": []}

    # 集合元数据键：
    # dialogue_samples_kb: book_name, chapter_id, scene_type
    # description_samples_kb: book_name, chapter_id, description_type
    # classic_excerpts: book_name, category, scene_type, style_tag
    targets = [
        ("dialogue", "dialogue_samples_kb", ("book_name", "scene_type")),
        (
            "description",
            "description_samples_kb",
            ("book_name", "description_type"),
        ),
        ("excerpts", "classic_excerpts", ("book_name", "category", "scene_type")),
    ]

    for result_key, collection_name, supported_keys in targets:
        try:
            res = chroma.query(
                collection_name,
                query_texts=[request.query],
                n_results=request.limit,
                where=_where_for(request, supported_keys),
            )
            if res and res.get("ids") and res["ids"][0]:
                for i, doc_id in enumerate(res["ids"][0]):
                    results[result_key].append({
                        "id": doc_id,
                        "text": res["documents"][0][i],
                        "metadata": res["metadatas"][0][i] if res.get("metadatas") else {},
                    })
        except Exception as e:
            logger.warning(f"样本搜索失败(collection={collection_name}): {e}")

    total = sum(len(v) for v in results.values())
    return {"success": True, "data": results, "total": total}


@router.get("/dialogue")
def search_dialogue(
    query: str = Query(..., description="搜索关键词"),
    book_name: Optional[str] = Query(None, description="书名"),
    scene_type: Optional[str] = Query(None, description="场景类型"),
    limit: int = Query(5, ge=1, le=20, description="返回数量"),
):
    """语义搜索对话样本 - 混合检索"""
    columns = ["id", "book_name", "chapter_id", "scene_type",
               "original_text", "emotional_tension", "subtext", "plot_function"]
    
    filters = {}
    if book_name:
        filters["book_name"] = book_name
    if scene_type:
        filters["scene_type"] = scene_type
    
    results = hybrid_search(
        table="dialogue_samples",
        collection="dialogue_samples_kb",
        columns=columns,
        query=query,
        filters=filters,
        limit=limit,
    )

    return {"success": True, "data": results, "total": len(results)}


@router.get("/description")
def search_description(
    query: str = Query(..., description="搜索关键词"),
    book_name: Optional[str] = Query(None, description="书名"),
    description_type: Optional[str] = Query(None, description="描写类型"),
    limit: int = Query(5, ge=1, le=20, description="返回数量"),
):
    """语义搜索描写样本 - 混合检索"""
    columns = ["id", "book_name", "chapter_id", "description_type",
               "original_text", "technique_analysis", "sensory_details"]
    
    filters = {}
    if book_name:
        filters["book_name"] = book_name
    if description_type:
        filters["description_type"] = description_type
    
    results = hybrid_search(
        table="description_samples",
        collection="description_samples_kb",
        columns=columns,
        query=query,
        filters=filters,
        limit=limit,
    )

    return {"success": True, "data": results, "total": len(results)}


@router.get("/classic")
def search_classic_excerpts(
    query: str = Query(..., description="搜索关键词"),
    book_name: Optional[str] = Query(None, description="书名"),
    style_tag: Optional[str] = Query(None, description="风格标签"),
    limit: int = Query(5, ge=1, le=20, description="返回数量"),
):
    """语义搜索经典摘录"""
    chroma = get_chroma_manager()

    where_filter = {}
    if book_name:
        where_filter["book_name"] = book_name
    if style_tag:
        where_filter["style_tag"] = style_tag

    where = where_filter if where_filter else None

    res = chroma.query(
        "classic_excerpts",
        query_texts=[query],
        n_results=limit,
        where=where,
    )

    items = []
    if res and res.get("ids"):
        for i, doc_id in enumerate(res["ids"][0]):
            items.append({
                "id": doc_id,
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i] if res.get("metadatas") else {},
            })

    return {"success": True, "data": items, "total": len(items)}
