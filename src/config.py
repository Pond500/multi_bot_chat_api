# src/config.py (Final Version)
import os
from dotenv import load_dotenv

# --- Explicitly load the .env file from the project root ---
# This is the robust way to ensure the .env file is always found.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dotenv_path = os.path.join(project_root, '.env')
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path=dotenv_path)

# --- Database Configuration ---
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")

# --- Qdrant Configuration ---
QDRANT_HOST = os.getenv("QDRANT_HOST")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 512))

# --- Model Parameters ---
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME")
LLM_API_BASE = os.getenv("LLM_API_BASE")
LLM_API_KEY = os.getenv("LLM_API_KEY")
CONTEXT_CHAR_LIMIT = int(os.getenv("CONTEXT_CHAR_LIMIT", 9000))

# --- Data Scripts Paths & Files ---
DOCS_ROOT_PATH = os.getenv("DOCS_ROOT_PATH")
FAQ_ROOT_PATH = os.getenv("FAQ_ROOT_PATH")
STATUS_LOG_FILE = os.getenv("STATUS_LOG_FILE")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH")