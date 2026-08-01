from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "press_releases"
INDEX_DIR = BASE_DIR / "chroma_db"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

COLLECTION_NAME = "igp_press_releases"

# Modelos servidos via Ollama, escolhidos para caber em ~5-6 GB de VRAM.
LLM_MODEL = "qwen2:7b"
EMBEDDING_MODEL = "bge-m3"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

RETRIEVAL_K = 5

SYSTEM_PROMPT = (
    "Você é um assistente que responde perguntas sobre o índice IGP-DI "
    "com base exclusivamente nos press releases da FGV/IBRE fornecidos como contexto. "
    "Responda em português, de forma objetiva, e cite o(s) press release(s) "
    "(nome do arquivo/mês) usados na resposta. "
    "Se a informação não estiver no contexto fornecido, diga claramente que "
    "não encontrou essa informação nos documentos disponíveis, em vez de inventar."
)
