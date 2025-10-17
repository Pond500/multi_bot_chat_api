# multi_bot_chat_api/src/api/endpoints.py

import time
import json
import asyncio
from typing import Dict, Any, List, Annotated

from fastapi import APIRouter, Depends, Request, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from llama_index.core import QueryBundle, Settings
from llama_index.core.llms import LLM
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.postprocessor import SentenceTransformerRerank
from qdrant_client import QdrantClient

# --- Import Core Components ---
from src.core.router import route_query
from src.core.retriever import hybrid_retrieve_with_rrf, get_parent_metadata, PreloadedRetriever
from src.core.memory import UserChatMemory
from src.core.bot_config_manager import get_bot_config_by_api_key, BotConfig

# --- Router & Models ---
router = APIRouter()

class ChatRequest(BaseModel):
    session_id: str
    query: str

# --- Dependencies ---
def get_llm() -> LLM: return Settings.llm
def get_reranker() -> SentenceTransformerRerank: return Settings.reranker
def get_qdrant_client() -> QdrantClient: return Settings.qdrant_client
def get_memory_manager() -> UserChatMemory: return Settings.user_memory_manager
def get_embed_model(): return Settings.embed_model

# --- Dependency ใหม่สำหรับจัดการ Config บอท ---
async def get_current_bot(x_api_key: Annotated[str, Header()]) -> BotConfig:
    bot_config = get_bot_config_by_api_key(x_api_key)
    if not bot_config:
        raise HTTPException(status_code=401, detail="Invalid API Key or Inactive Bot")
    return bot_config

# --- API ENDPOINTS ---
@router.post("/chat", response_class=JSONResponse)
async def chat_with_routing(
    request: ChatRequest,
    bot_config: BotConfig = Depends(get_current_bot), # <-- [1] เพิ่ม Dependency
    llm: LLM = Depends(get_llm),
    reranker: SentenceTransformerRerank = Depends(get_reranker),
    qdrant_client: QdrantClient = Depends(get_qdrant_client),
    user_memory_manager: UserChatMemory = Depends(get_memory_manager),
    embed_model = Depends(get_embed_model)
) -> Dict[str, Any]:
    start_time = time.time()

    try:
        chat_memory = await user_memory_manager.get_memory(request.session_id)

        # [2] แก้ไข: ส่ง routing_prompt แบบไดนามิกเข้าไป
        decision = await route_query(request.query, chat_memory.get(), llm, bot_config.routing_prompt)

        if decision == 'ABOUT_BOT':
            full_response_text = bot_config.about_bot_message # <-- [3] ใช้ค่าจาก DB
        elif decision == 'OUT_OF_SCOPE':
            full_response_text = bot_config.refusal_message # <-- [4] ใช้ค่าจาก DB
        elif decision == 'RAG':
            # [5] แก้ไข: ส่ง qdrant_collection_name แบบไดนามิก
            retrieved_nodes = await hybrid_retrieve_with_rrf(request.query, qdrant_client, embed_model, bot_config.qdrant_collection_name, top_k=15)
            reranked_nodes = reranker.postprocess_nodes(retrieved_nodes, query_bundle=QueryBundle(request.query))

            if not reranked_nodes:
                full_response_text = "ขออภัยค่ะ ขณะนี้ยังไม่พบข้อมูลที่ตรงกับคำถามของคุณ"
            else:
                dummy_retriever = PreloadedRetriever(reranked_nodes)
                chat_engine = CondensePlusContextChatEngine.from_defaults(
                    retriever=dummy_retriever,
                    llm=llm, 
                    memory=chat_memory, 
                    system_prompt=bot_config.system_prompt # <-- [6] ใช้ค่าจาก DB
                )
                response = await chat_engine.achat(request.query) 
                full_response_text = response.response
        else: # AMBIGUOUS, FAQ_LINK, NEW_TOPIC etc.
            full_response_text = "ขออภัยค่ะ ขณะนี้ยังไม่สามารถตอบคำถามประเภทนี้ได้"

    except Exception as e:
        full_response_text = f"ขออภัยค่ะ เกิดข้อผิดพลาด: {e}"

    elapsed = time.time() - start_time
    return JSONResponse(content={
        "bot_name": bot_config.bot_name,
        "response": full_response_text,
        "time_seconds": f"{elapsed:.3f}s"
    })