"""
Data Ingestion Script for RAG Pipeline

This script reads text data from a source file, chunks it into smaller pieces,
generates embeddings using OpenAI, and stores them in Pinecone for later retrieval.

Usage:
    1. Add your knowledge base content to data/sources.txt
    2. Ensure your .env file has OPENAI_API_KEY and PINECONE_API_KEY set
    3. Run: python ingest.py
"""

import os
import uuid
import time
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI
import tiktoken

# Load environment variables from .env file
load_dotenv()

# ================= CONFIG =================
# API Keys loaded from environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "openai")

# Embedding model configuration
OPENAI_MODEL = "text-embedding-3-small"

# Chunking settings
MIN_TOKENS = 50        # Minimum tokens per chunk (filters out tiny chunks)
BATCH_SIZE = 50        # Number of vectors to upsert at once (Pinecone limit)

# Source data file
SOURCE_FILE = "data/sources.txt"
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

# Tokenizer for counting tokens (matches OpenAI's encoding)
enc = tiktoken.get_encoding("cl100k_base")


def split_chunks(text: str) -> list[str]:
    """
    Split text into chunks based on '===' delimiter.
    
    Each chunk should be a logical section of your knowledge base.
    Chunks smaller than MIN_TOKENS are filtered out.
    
    Args:
        text: Raw text content with '===' as section delimiters
        
    Returns:
        List of text chunks ready for embedding
    """
    chunks = []
    current = []

    for line in text.splitlines():
        # Start a new chunk when we see a delimiter
        if line.startswith("===") and current:
            chunks.append("\n".join(current).strip())
            current = []
        current.append(line)

    # Don't forget the last chunk
    if current:
        chunks.append("\n".join(current).strip())

    # Filter out chunks that are too small to be useful
    return [c for c in chunks if len(enc.encode(c)) > MIN_TOKENS]


# ================= MAIN EXECUTION =================
if __name__ == "__main__":
    # Load source data
    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        raw = f.read()

    chunks = split_chunks(raw)
    total = len(chunks)

    print(f"[INFO] Loaded {total} chunks from {SOURCE_FILE}")

    # Track progress
    vectors_batch = []
    uploaded = 0
    start_total = time.time()

    # Process each chunk: embed and prepare for upsert
    for i, chunk in enumerate(chunks, start=1):
        token_count = len(enc.encode(chunk))
        chunk_id = str(uuid.uuid4())

        print(f"[EMBED] {i}/{total} | tokens={token_count} | id={chunk_id}")

        # Generate embedding via OpenAI
        t0 = time.time()
        emb = client.embeddings.create(
            model=OPENAI_MODEL,
            input=chunk
        ).data[0].embedding
        t1 = time.time()

        print(f"[OK]   embedding generated in {t1 - t0:.2f}s")

        # Prepare vector with metadata for retrieval
        vectors_batch.append({
            "id": chunk_id,
            "values": emb,
            "metadata": {
                "text": chunk,           # Original text for retrieval
                "tokens": token_count,   # Token count for reference
                "source": SOURCE_FILE,   # Source file path
                "chunk_index": i         # Position in source
            }
        })

        # Batch upsert to Pinecone (more efficient than one-by-one)
        if len(vectors_batch) >= BATCH_SIZE:
            index.upsert(vectors_batch)
            uploaded += len(vectors_batch)
            print(f"[UPSERT] Uploaded batch | total_uploaded={uploaded}")
            vectors_batch = []

    # Upload any remaining vectors
    if vectors_batch:
        index.upsert(vectors_batch)
        uploaded += len(vectors_batch)
        print(f"[UPSERT] Uploaded final batch | total_uploaded={uploaded}")

    # Print summary
    end_total = time.time()

    print("========================================")
    print(f"[DONE] Ingest complete")
    print(f"[STATS] chunks_ingested = {uploaded}")
    print(f"[STATS] total_time = {end_total - start_total:.2f}s")
    print(f"[STATS] avg_time_per_chunk = {(end_total - start_total)/uploaded:.2f}s")
