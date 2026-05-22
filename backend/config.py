import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# LLM
LLM_MODEL = "llama-3.3-70b-versatile"

# Embeddings (via Pinecone Inference API — cloud, no local compute)
EMBEDDING_MODEL = "multilingual-e5-large"  # Pinecone-hosted model
EMBEDDING_DIMENSION = 1024

# Pinecone
PINECONE_INDEX_NAME = "doc-assistant"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"

# Chunking — 512 tokens with 50 overlap.
# Why 512? Large enough to capture full ideas/paragraphs,
# small enough for precise retrieval. 50-token overlap
# prevents context loss at chunk boundaries.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# Retrieval
TOP_K = 4  # Top 4 most relevant chunks fed to LLM

# Uploads directory
UPLOADS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)


def validate_config():
    """Raise if required env vars are missing."""
    missing = []
    for key, val in [
        ("GROQ_API_KEY", GROQ_API_KEY),
        ("HF_TOKEN", HF_TOKEN),
        ("PINECONE_API_KEY", PINECONE_API_KEY),
    ]:
        if not val:
            missing.append(key)
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            "Check your .env file."
        )
