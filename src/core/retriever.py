# multi_bot_chat_api/src/core/retriever.py (เวอร์ชันแก้ไขแล้ว)

import asyncio
import psycopg2
from typing import Dict, Any, List
from qdrant_client import QdrantClient, models
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.retrievers import BaseRetriever

# Import config ของเรา
from src import config

def get_parent_metadata(item_ids: List[int]) -> Dict[int, Any]:
    """
    ดึงข้อมูล parent document จาก PostgreSQL.
    """
    parent_data = {}
    if not item_ids:
        return parent_data
    conn = None
    try:
        conn = psycopg2.connect(
            dbname=config.DB_NAME, user=config.DB_USER, 
            password=config.DB_PASS, host=config.DB_HOST, port=config.DB_PORT
        )
        with conn.cursor() as cur:
            query = "SELECT id, source_type, title, url, metadata FROM knowledge_items WHERE id = ANY(%s)"
            cur.execute(query, (list(set(item_ids)),))
            for row in cur.fetchall():
                parent_data[row[0]] = {
                    "id": row[0], "source_type": row[1], "title": row[2], 
                    "url": row[3], "metadata": row[4] or {}
                }
    except Exception as e:
        print(f"!!! Error fetching parent metadata: {e}")
    finally:
        if conn:
            conn.close()
    return parent_data

async def hybrid_retrieve_with_rrf(
    query_str: str, 
    qdrant_client: QdrantClient, 
    embed_model, 
    collection_name: str,
    top_k: int = 10, 
    rrf_k: int = 60
) -> List[NodeWithScore]:
    """
    ทำการค้นหาแบบ Hybrid และรวมผลลัพธ์ด้วย RRF.
    """
    query_embedding = embed_model.get_query_embedding(query_str)
    
    vector_search_task = asyncio.to_thread(
        qdrant_client.search,
        collection_name=collection_name,
        query_vector=query_embedding,
        limit=top_k * 2
    )

    keyword_search_task = asyncio.to_thread(
        qdrant_client.scroll,
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="text", match=models.MatchText(text=query_str))]
        ),
        limit=top_k * 2
    )

    vector_results, (keyword_results, _) = await asyncio.gather(vector_search_task, keyword_search_task)
    
    rrf_scores = {}
    all_points = {}

    for rank, point in enumerate(vector_results):
        all_points[point.id] = point
        if point.id not in rrf_scores:
            rrf_scores[point.id] = 0
        rrf_scores[point.id] += 1 / (rrf_k + rank + 1)

    for rank, point in enumerate(keyword_results):
        all_points[point.id] = point
        if point.id not in rrf_scores:
            rrf_scores[point.id] = 0
        rrf_scores[point.id] += 1 / (rrf_k + rank + 1)
        
    if not rrf_scores:
        return []

    sorted_ids = [item[0] for item in sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)]
    top_ids = sorted_ids[:top_k]
    
    retrieved_nodes = []
    for doc_id in top_ids:
        point = all_points.get(doc_id)
        if point:
            payload = point.payload or {}
            text_content = payload.get("text", "")
            node = TextNode(
                text=text_content,
                id_=str(point.id),
                metadata=payload
            )
            retrieved_nodes.append(NodeWithScore(node=node, score=rrf_scores[doc_id]))
            
    return retrieved_nodes

class PreloadedRetriever(BaseRetriever):
    """Custom retriever ที่ใช้ list ของ nodes ที่ดึงมาแล้ว."""
    def __init__(self, nodes: List[NodeWithScore]):
        self._nodes = nodes
        
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._nodes
    
    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._nodes