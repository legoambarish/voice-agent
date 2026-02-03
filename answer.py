"""
Answer Generation Module for RAG Pipeline

This module generates answers to questions using GPT-4 with context
retrieved from the knowledge base (RAG - Retrieval Augmented Generation).

Usage:
    from answer import answer_question
    response = answer_question("What are your business hours?")
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
from retrieve import retrieve_context

# Load environment variables from .env file
load_dotenv()

# ================= CONFIG =================
# API key loaded from environment (set in .env file)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# GPT model for answer generation
GPT_MODEL = "gpt-4.1-mini"

# System prompt - loaded from .env, customize for your use case!
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful AI assistant. Answer questions based on the provided context. Keep responses concise and professional.")
# =========================================

# Validate required environment variables
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment. Please set it in your .env file.")

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)


def answer_question(question: str) -> str:
    """
    Generate an answer to a question using RAG.
    
    1. Retrieves relevant context from the knowledge base
    2. Sends context + question to GPT-4
    3. Returns the generated answer
    
    Args:
        question: The user's question
        
    Returns:
        AI-generated answer based on retrieved context
    """
    # Retrieve relevant context from knowledge base
    context_chunks = retrieve_context(question, top_k=4)
    context = "\n\n".join(context_chunks)

    # Generate answer using GPT with context
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}"
            }
        ],
        temperature=0.1  # Low temperature for more consistent answers
    )

    return response.choices[0].message.content.strip()


# ================= TEST MODE =================
if __name__ == "__main__":
    # Simple CLI for testing answer generation
    q = input("Question: ")
    print("\nGenerating answer...\n")
    print(answer_question(q))
