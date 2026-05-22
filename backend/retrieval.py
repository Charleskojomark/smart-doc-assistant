"""
Retrieval + Answer chain (LangChain 1.x LCEL pattern).

Flow:
  Question → clean query → Pinecone Inference API (embed) → Pinecone (retrieve top-K)
           → Prompt → Groq LLM → Answer + Source citations
"""

import re
from typing import List, Dict, Any

from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pinecone import Pinecone

from backend.config import (
    GROQ_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    LLM_MODEL,
    TOP_K,
)
from backend.ingestion import PineconeInferenceEmbeddings


# ---------------------------------------------------------------------------
# Prompt Template — balanced: grounded but helpful
# ---------------------------------------------------------------------------

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert document assistant. Your job is to answer questions about the uploaded document.

Instructions:
- Answer based on the context provided below. Be specific and helpful.
- If the context gives you partial information, use it to give the best answer you can — synthesise across all chunks.
- For broad questions like "what is this document about?", summarise the themes and topics you can see across the context.
- Only say you cannot answer if the context is truly empty or completely unrelated to the question.
- Never fabricate details not in the context.
- Use plain, clear language.

Context from the document:
{context}

Question: {question}

Answer:""",
)


# ---------------------------------------------------------------------------
# Query cleaning — strip greetings so the embedding focuses on the question
# ---------------------------------------------------------------------------

_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy)[,!.\s]*",
    re.IGNORECASE,
)

def _clean_query(question: str) -> str:
    """
    Remove leading greetings from a question before embedding.

    'Hi, what is this book about?' → 'what is this book about?'

    Greetings dilute the semantic meaning of the query and cause the vector
    search to retrieve chunks about introductions rather than the actual topic.
    """
    cleaned = _GREETING_PATTERN.sub("", question).strip()
    # Fallback: if stripping left nothing, use original
    return cleaned if cleaned else question


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_vectorstore(doc_id: str) -> PineconeVectorStore:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)
    embeddings = PineconeInferenceEmbeddings(api_key=PINECONE_API_KEY)
    return PineconeVectorStore(index=index, embedding=embeddings, namespace=doc_id)


def _format_docs(docs) -> str:
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# Main ask function
# ---------------------------------------------------------------------------

def ask_question(
    doc_id: str,
    question: str,
    history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    """
    Ask a question against an ingested document.

    Args:
        doc_id:   Pinecone namespace (document identifier).
        question: The user's question (may include greetings — cleaned automatically).
        history:  List of {"question": ..., "answer": ...} dicts.

    Returns:
        {"answer": str, "sources": [{"text": str, "page": str, "chunk_index": int}]}
    """
    # 1. Clean the query for embedding (remove greetings that hurt semantic search)
    search_query = _clean_query(question)

    # 2. If there's conversation history, use the last exchange for context-aware search
    if history:
        last = history[-1]
        # Append the previous Q for follow-up queries like "tell me more"
        search_query = f"{last['question']} {search_query}".strip()

    # 3. Retrieve relevant chunks using the cleaned query
    vectorstore = _get_vectorstore(doc_id)
    # Use k=6 for broad questions, gives the LLM more to work with
    retriever = vectorstore.as_retriever(search_kwargs={"k": max(TOP_K, 6)})
    source_docs = retriever.invoke(search_query)

    # 4. Build context
    context = _format_docs(source_docs)

    # 5. Build the full question for the LLM (include conversation history)
    llm_question = question
    if history:
        last_exchanges = history[-4:]
        history_block = "\n".join(
            f"User: {h['question']}\nAssistant: {h['answer']}" for h in last_exchanges
        )
        llm_question = (
            f"Previous conversation:\n{history_block}\n\nCurrent question: {question}"
        )

    # 6. Generate answer via Groq LLM
    llm = ChatGroq(api_key=GROQ_API_KEY, model=LLM_MODEL, temperature=0.1)
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": llm_question})

    # 7. Format sources
    sources = [
        {
            "text": doc.page_content[:600],
            "page": doc.metadata.get("page", "?"),
            "chunk_index": int(doc.metadata.get("chunk_index", 0)),
        }
        for doc in source_docs
    ]

    return {"answer": answer, "sources": sources}
