"""
Context Retrieval Module for RAG Pipeline

This module provides semantic search functionality using Pinecone vector database.
Given a question, it finds the most relevant chunks from your knowledge base.

Usage:
    from retrieve import retrieve_context
    chunks = retrieve_context("What is your return policy?", top_k=4)
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# ================= CONFIG =================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "openai")

# Embedding model (must match the one used during ingestion!)
EMBEDDING_MODEL = "text-embedding-3-small"
# =========================================

# Validate required environment variables
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in your .env file.")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in environment. Please set it in your .env file.")

# Initialize API clients
client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX)


def retrieve_context(question: str, top_k: int = 4) -> list[str]:
    """
    Retrieve relevant context chunks for a given question.
    
    Uses semantic search to find the most similar chunks from the
    knowledge base stored in Pinecone.
    
    Args:
        question: The user's question to find context for
        top_k: Number of relevant chunks to retrieve (default: 4)
        
    Returns:
        List of text chunks most relevant to the question
    """
    # Generate embedding for the question
    emb = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=question
    ).data[0].embedding

    # Query Pinecone for similar vectors
    res = index.query(
        vector=emb,
        top_k=top_k,
        include_metadata=True
    )

    # Extract and return the text content from matches
    return [m["metadata"]["text"] for m in res["matches"]]


# ================= TEST MODE =================
if __name__ == "__main__":
    # Simple CLI for testing retrieval
    q = input("Question: ")
    chunks = retrieve_context(q)

    print(f"\nFound {len(chunks)} relevant chunks:\n")
    for i, c in enumerate(chunks, 1):
        print(f"--- Chunk {i} ---")
        print(c[:500] + "..." if len(c) > 500 else c)
        print()
