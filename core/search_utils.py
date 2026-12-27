"""
混合检索工具模块
提供统一的混合检索接口，支持向量召回 + SQL 过滤 + 去重合并
"""
import re
import logging
from typing import Optional, List, Dict, Any
from core.db import get_db_manager
from core.chroma_client import get_chroma_manager

logger = logging.getLogger(__name__)

# 表名白名单，防止 SQL 注入
def _get_allowed_tables():
    from core.db import DatabaseManager
    return set(DatabaseManager.TABLE_SCHEMAS.keys())
ALLOWED_TABLES = _get_allowed_tables()
# (was hardcoded, now auto-generated from TABLE_SCHEMAS)

# 字段名白名单，防止 SQL 注入（仅允许字母、数字、下划线）
_FIELD_NAME_RE = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')

def _build_chroma_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """把过滤条件转换为 Chroma where 表达式（多个条件用 $and 组合）。"""
    if not filters:
        return None
    clauses = []
    for field, value in filters.items():
        if value is None or value == "":
            continue
        if not _FIELD_NAME_RE.match(field):
            logger.warning(f"跳过非法过滤字段名: {field}")
            continue
        clauses.append({field: value})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _build_sql_filters(filters: Optional[Dict[str, Any]]):
    """构建 SQL WHERE 子句与参数，返回 (where_sql, params)。"""
    where_sql = " WHERE 1=1"
    params: List[Any] = []
    if not filters:
        return where_sql, params
    for field, value in filters.items():
        if value is None or value == "":
            continue
        # 字段名白名单校验，防止 SQL 注入
        if not _FIELD_NAME_RE.match(field):
            logger.warning(f"跳过非法字段名: {field}")
            continue
        if field == "book_name":
            where_sql += f" AND {field} = ?"
            params.append(value)
        else:
            where_sql += f" AND {field} LIKE ?"
            params.append(f"%{value}%")
    return where_sql, params


def hybrid_search(
    table: str,
    collection: Optional[str] = None,
    columns: Optional[List[str]] = None,
    query: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    混合检索：向量召回 + SQL 过滤 + 去重合并

    1. 如果有 query 且提供了 collection：ChromaDB 向量召回 Top-K（过滤条件下推到向量查询）
    2. SQL 按过滤条件取回完整行；语义命中的 id 优先排序，再补充结构化结果
    3. 所有结果统一为“表行字段 + source（semantic/structured）”，按 id 去重
    4. 总数不超过 limit；语义结果不会挤掉全部 SQL 结果；Chroma 异常记录日志并降级

    Args:
        table: SQLite 表名（必须在白名单中）
        collection: ChromaDB 集合名；为 None 时只走 SQL
        columns: 列名列表
        query: 语义搜索关键词
        filters: 过滤条件字典 {字段名: 值}
        limit: 返回数量上限

    Returns:
        去重合并后的结果列表

    Raises:
        ValueError: 表名不在白名单中
    """
    # 表名白名单验证
    if table not in ALLOWED_TABLES:
        raise ValueError(f"表名 {table} 不在白名单中，允许的表：{', '.join(sorted(ALLOWED_TABLES))}")

    columns = list(columns) if columns else []
    if columns and "id" not in columns:
        columns = ["id"] + columns
    col_str = ", ".join(columns) if columns else "*"

    db = get_db_manager()
    cursor = db.connect().cursor()
    seen_ids = set()
    results: List[Dict[str, Any]] = []

    # 1. 向量召回：只取语义排序后的 id，再用 SQL 取完整行，保证返回结构一致
    semantic_ids: List[str] = []
    if query and collection:
        try:
            chroma = get_chroma_manager()
            chroma_res = chroma.query(
                collection,
                query_texts=[query],
                n_results=limit,
                where=_build_chroma_where(filters),
            )
            if chroma_res and chroma_res.get("ids"):
                for doc_id in chroma_res["ids"][0]:
                    if doc_id and doc_id not in semantic_ids:
                        semantic_ids.append(doc_id)
        except Exception as e:
            logger.warning(
                f"向量召回失败(collection={collection})，降级为结构化检索: {e}"
            )

    where_sql, params = _build_sql_filters(filters)

    # 2. 取回语义命中的完整行（保持语义顺序）
    if semantic_ids:
        placeholders = ",".join("?" for _ in semantic_ids)
        sql = (
            f"SELECT {col_str} FROM {table}{where_sql} "
            f"AND id IN ({placeholders}) LIMIT ?"
        )
        cursor.execute(sql, params + semantic_ids + [limit])
        actual_columns = (
            [desc[0] for desc in cursor.description]
            if cursor.description
            else columns
        )
        rows_by_id = {
            row_dict.get("id"): row_dict
            for row_dict in (dict(zip(actual_columns, row)) for row in cursor.fetchall())
        }
        for sid in semantic_ids:
            row_dict = rows_by_id.get(sid)
            if row_dict is not None and sid not in seen_ids:
                seen_ids.add(sid)
                row_dict["source"] = "semantic"
                results.append(row_dict)

    # 3. SQL 结构化补充：为结构化结果保留配额，避免被语义结果全部挤掉
    remaining = limit - len(results)
    if remaining > 0:
        sql = f"SELECT {col_str} FROM {table}{where_sql}"
        sql_params = list(params)
        if seen_ids:
            placeholders = ",".join("?" for _ in seen_ids)
            sql += f" AND id NOT IN ({placeholders})"
            sql_params.extend(sorted(seen_ids))
        sql += " LIMIT ?"
        sql_params.append(remaining)
        cursor.execute(sql, sql_params)
        actual_columns = (
            [desc[0] for desc in cursor.description]
            if cursor.description
            else columns
        )
        for row in cursor.fetchall():
            row_dict = dict(zip(actual_columns, row))
            row_id = row_dict.get("id", "")
            if row_id and row_id not in seen_ids:
                seen_ids.add(row_id)
                row_dict["source"] = "structured"
                results.append(row_dict)

    return results[:limit]
