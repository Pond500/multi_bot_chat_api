# multi_bot_chat_api/src/main_api.py

import uvicorn
import tiktoken
from fastapi import FastAPI
from qdrant_client import QdrantClient
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.postprocessor import SentenceTransformerRerank

# Import config และ router ของเรา
from src import config
from src.api.endpoints import router as api_router
from src.core.memory import UserChatMemory

# --- 1. GLOBAL SETUP & MODEL LOADING ---
print("--- Initializing Multi-Bot Chat API ---")
try:
    Settings.tokenizer = tiktoken.get_encoding("cl100k_base")
except:
    Settings.tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")

print("Loading AI Models and setting up clients...")
Settings.embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)
Settings.llm = OpenAILike(
    model=config.LLM_MODEL_NAME, 
    api_base=config.LLM_API_BASE, 
    api_key=config.LLM_API_KEY,
    is_chat_model=True
)
Settings.reranker = SentenceTransformerRerank(model=config.RERANKER_MODEL_NAME, top_n=3)

# Client ที่เชื่อมต่อไปยัง DB กลาง
Settings.qdrant_client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
Settings.user_memory_manager = UserChatMemory()
print("✅ AI Models and clients are ready.")

# --- 2. CREATE FASTAPI APP ---
app = FastAPI(
    title="Multi-Bot RAG Chat API",
    description="A flexible RAG API capable of serving multiple bots with different personas and knowledge bases.",
    version="2.0.0",
)

# --- 3. INCLUDE ROUTER ---
app.include_router(api_router)
print("✅ API router included.")

# --- 4. RUN APP ---
if __name__ == "__main__":
    uvicorn.run("src.main_api:app", host="0.0.0.0", port=8000, reload=True)