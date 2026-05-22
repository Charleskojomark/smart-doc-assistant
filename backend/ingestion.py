"""
Document ingestion pipeline.

Flow:
  PDF file → LlamaIndex (load + chunk) → Pinecone Inference API (embed) → Pinecone (store)

Embeddings use Pinecone's hosted 'multilingual-e5-large' model (1024-dim).
No local compute, no HuggingFace dependency.
"""

import time
from typing import List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from backend.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_REGION,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


# ---------------------------------------------------------------------------
# Pinecone Inference Embeddings (100% cloud, uses your Pinecone API key)
# ---------------------------------------------------------------------------

class PineconeInferenceEmbeddings(Embeddings):
    """
    Wraps Pinecone's Inference API for sentence embeddings.
    Model: multilingual-e5-large (1024 dims).
    Fully cloud-based — no local model download.
    """

    def __init__(self, api_key: str, model: str = EMBEDDING_MODEL):
        self.pc = Pinecone(api_key=api_key)
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document passages (batched in 96s)."""
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), 96):
            batch = texts[i : i + 96]
            result = self.pc.inference.embed(
                model=self.model,
                inputs=batch,
                parameters={"input_type": "passage", "truncate": "END"},
            )
            all_embeddings.extend(item.values for item in result)
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query."""
        result = self.pc.inference.embed(
            model=self.model,
            inputs=[text],
            parameters={"input_type": "query", "truncate": "END"},
        )
        return result[0].values


# ---------------------------------------------------------------------------
# Pinecone index helpers
# ---------------------------------------------------------------------------

def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=PINECONE_API_KEY)


def ensure_pinecone_index() -> None:
    """Create the Pinecone index if it doesn't exist yet."""
    pc = get_pinecone_client()
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        # Wait for index to be ready
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)


def get_vectorstore(namespace: str) -> PineconeVectorStore:
    pc = get_pinecone_client()
    index = pc.Index(PINECONE_INDEX_NAME)
    embeddings = PineconeInferenceEmbeddings(api_key=PINECONE_API_KEY)
    return PineconeVectorStore(index=index, embedding=embeddings, namespace=namespace)


# ---------------------------------------------------------------------------
# Main ingestion function
# ---------------------------------------------------------------------------

def ingest_document(file_path: str, doc_id: str) -> int:
    """
    Load a PDF, chunk it, embed via Pinecone Inference API, store in Pinecone.

    Args:
        file_path: Absolute path to the PDF file.
        doc_id:    Unique identifier used as Pinecone namespace.

    Returns:
        Number of chunks stored.
    """
    # 1. Load PDF with LlamaIndex
    reader = SimpleDirectoryReader(input_files=[file_path])
    documents = reader.load_data()

    # 2. Chunk — 512 tokens, 50 overlap
    #    Why 512? Captures full ideas; small enough for precise retrieval.
    #    50 overlap prevents context loss at chunk boundaries.
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)

    if not nodes:
        raise ValueError("No text could be extracted from the document.")

    # 3. Convert to LangChain Documents
    lc_docs = [
        Document(
            page_content=node.text,
            metadata={
                "doc_id": doc_id,
                "chunk_index": i,
                "source": file_path,
                "page": str(
                    node.metadata.get("page_label", node.metadata.get("page", "?"))
                ),
            },
        )
        for i, node in enumerate(nodes)
    ]

    # 4. Ensure Pinecone index exists
    ensure_pinecone_index()

    # 5. Clear existing namespace (supports re-ingestion)
    pc = get_pinecone_client()
    index = pc.Index(PINECONE_INDEX_NAME)
    try:
        index.delete(delete_all=True, namespace=doc_id)
    except Exception:
        pass  # Namespace may not exist yet — fine

    # 6. Embed via Pinecone Inference API and store
    embeddings = PineconeInferenceEmbeddings(api_key=PINECONE_API_KEY)
    vectorstore = PineconeVectorStore(
        index=index, embedding=embeddings, namespace=doc_id
    )
    vectorstore.add_documents(lc_docs)

    return len(lc_docs)
