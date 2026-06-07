"""
RAG-Powered Insight Generation System
--------------------------------------
Retrieval-Augmented Generation pipeline using LangChain, FAISS, and OpenAI.
Generates grounded, citation-backed KPI summaries with hallucination detection
and structured JSON output for downstream dashboards.

Author: Subhash Dande
"""

import os
import json
import hashlib
from typing import Any

import numpy as np
import faiss
from openai import OpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS as LangFAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import Document

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
EMBED_MODEL    = "text-embedding-3-small"
CHAT_MODEL     = "gpt-4o-mini"
TOP_K          = 5
CONFIDENCE_THRESHOLD = 0.75   # below this → flag possible hallucination


# ─────────────────────────────────────────────
# Sample KPI data (replace with real DB / CSV)
# ─────────────────────────────────────────────
SAMPLE_KPI_DOCS = [
    "Q1 2024: Revenue $4.2M (+12% YoY). Customer acquisition cost $180. Churn rate 3.1%.",
    "Q2 2024: Revenue $4.8M (+8% QoQ). NPS score 72. Support ticket volume down 15%.",
    "Q3 2024: Revenue $5.1M. Feature adoption rate 68%. Average session duration 8.4 min.",
    "Q4 2024: Revenue $5.9M. Annual recurring revenue $21M. Gross margin 74%.",
    "Jan 2025: Revenue $1.6M. New enterprise clients: 3. Renewal rate 91%.",
    "Feb 2025: Revenue $1.7M. Pipeline coverage 3.2x. Demo-to-close rate 24%.",
]


# ─────────────────────────────────────────────
# 1. Build FAISS Vector Store
# ─────────────────────────────────────────────
def build_vector_store(texts: list[str]) -> LangFAISS:
    """Embed documents and store in FAISS index."""
    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY, model=EMBED_MODEL)
    docs = [Document(page_content=t, metadata={"source": f"doc_{i}"}) for i, t in enumerate(texts)]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    splits = splitter.split_documents(docs)
    vector_store = LangFAISS.from_documents(splits, embeddings)
    return vector_store


# ─────────────────────────────────────────────
# 2. Retrieve Relevant Chunks
# ─────────────────────────────────────────────
def retrieve(vector_store: LangFAISS, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """Retrieve top-k chunks with similarity scores."""
    results = vector_store.similarity_search_with_score(query, k=k)
    return results  # list of (Document, score)


# ─────────────────────────────────────────────
# 3. Structured Function Calling Schema
# ─────────────────────────────────────────────
INSIGHT_FUNCTION = {
    "name": "generate_kpi_insight",
    "description": "Extract structured KPI insight from retrieved context.",
    "parameters": {
        "type": "object",
        "properties": {
            "summary":            {"type": "string", "description": "2-3 sentence plain-language summary."},
            "key_metric":         {"type": "string", "description": "Most important metric mentioned."},
            "metric_value":       {"type": "string", "description": "Value of the key metric."},
            "trend":              {"type": "string", "enum": ["up", "down", "flat", "unknown"]},
            "anomalies":          {"type": "array", "items": {"type": "string"}, "description": "List of anomalies or risks detected."},
            "recommended_action": {"type": "string", "description": "Suggested next action for leadership."},
            "confidence_score":   {"type": "number", "description": "0-1 confidence that output is grounded in context."},
            "sources":            {"type": "array", "items": {"type": "string"}, "description": "Source doc IDs used."},
        },
        "required": ["summary", "key_metric", "metric_value", "trend", "anomalies", "recommended_action", "confidence_score", "sources"],
    },
}


# ─────────────────────────────────────────────
# 4. Generate Grounded Insight via LLM
# ─────────────────────────────────────────────
def generate_insight(query: str, context_chunks: list[tuple[Document, float]]) -> dict[str, Any]:
    """
    Generate a structured JSON insight grounded in retrieved context.
    Uses OpenAI function calling to enforce typed output.
    """
    client = OpenAI(api_key=OPENAI_API_KEY)

    context_text = "\n\n".join(
        f"[Source: {doc.metadata['source']}]\n{doc.page_content}"
        for doc, score in context_chunks
    )
    source_ids = [doc.metadata["source"] for doc, _ in context_chunks]

    system_prompt = (
        "You are a data analyst generating KPI insights ONLY from the provided context. "
        "Do NOT invent metrics. If a metric is not in context, say 'unknown'. "
        "Set confidence_score low (< 0.5) if context does not clearly support the answer."
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        tools=[{"type": "function", "function": INSIGHT_FUNCTION}],
        tool_choice={"type": "function", "function": {"name": "generate_kpi_insight"}},
    )

    args = json.loads(response.choices[0].message.tool_calls[0].function.arguments)
    args["sources"] = source_ids  # override with actual retrieved sources
    return args


# ─────────────────────────────────────────────
# 5. Safety Guardrail: Hallucination Detection
# ─────────────────────────────────────────────
def validate_output(insight: dict[str, Any], context_chunks: list[tuple[Document, float]]) -> dict[str, Any]:
    """
    Check if key metric value appears in retrieved context.
    Flag output if confidence is below threshold.
    """
    combined_context = " ".join(doc.page_content for doc, _ in context_chunks).lower()
    metric_val = insight.get("metric_value", "").lower()
    grounded   = metric_val in combined_context or metric_val == "unknown"

    insight["hallucination_risk"] = not grounded or insight.get("confidence_score", 1.0) < CONFIDENCE_THRESHOLD
    if insight["hallucination_risk"]:
        insight["warning"] = "⚠️ Output may not be fully grounded in source data. Human review recommended."
    return insight


# ─────────────────────────────────────────────
# 6. Full RAG Pipeline
# ─────────────────────────────────────────────
def run_rag_pipeline(query: str, documents: list[str] = SAMPLE_KPI_DOCS) -> dict[str, Any]:
    """
    End-to-end RAG pipeline:
      1. Build / load FAISS index
      2. Retrieve relevant chunks
      3. Generate structured insight via LLM function calling
      4. Validate output for hallucination risk
    """
    print(f"\n🔍 Query: {query}")
    print("─" * 60)

    vector_store = build_vector_store(documents)
    chunks       = retrieve(vector_store, query)

    print(f"📄 Retrieved {len(chunks)} chunks (top score: {chunks[0][1]:.3f})")

    insight   = generate_insight(query, chunks)
    validated = validate_output(insight, chunks)

    print(f"✅ Confidence: {validated['confidence_score']:.2f}")
    if validated.get("hallucination_risk"):
        print(f"⚠️  {validated.get('warning', 'Hallucination risk detected.')}")

    return validated


# ─────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────
if __name__ == "__main__":
    queries = [
        "What was the revenue trend in Q4 2024?",
        "What is the churn rate and how has NPS changed?",
        "Are there any anomalies in recent pipeline metrics?",
    ]
    results = []
    for q in queries:
        result = run_rag_pipeline(q)
        results.append(result)
        print(json.dumps(result, indent=2))

    # Save structured outputs for dashboard consumption
    with open("rag_insights_output.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n💾 Saved to rag_insights_output.json")
