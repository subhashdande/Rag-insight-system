# RAG-Powered Insight Generation System

A production-grade **Retrieval-Augmented Generation (RAG)** pipeline that generates grounded, citation-backed KPI summaries using LangChain, FAISS, and OpenAI — with built-in hallucination detection and structured JSON output for downstream dashboards.

## Architecture

```
KPI Documents
     │
     ▼
OpenAI Embeddings (text-embedding-3-small)
     │
     ▼
FAISS Vector Store ──► Similarity Search (Top-K)
                              │
                              ▼
                    Retrieved Context Chunks
                              │
                              ▼
              GPT-4o-mini + Function Calling
                              │
                              ▼
                   Structured JSON Output
                    {summary, metric, trend,
                     anomalies, action, confidence}
                              │
                              ▼
               Hallucination / Safety Guardrail
                              │
                              ▼
                  Dashboard-Ready JSON Output
```

## Features

- **RAG pipeline** with FAISS vector database and OpenAI embeddings
- **Structured function calling** enforcing typed JSON output (metrics, trends, anomalies, recommended actions)
- **Hallucination detection** via confidence scoring and context grounding validation
- **Safety guardrails** flagging outputs not supported by source data
- **Citation tracking** — every output includes source document IDs
- **Plug-and-play** — swap in any document corpus (CSV, DB, PDF)

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
export OPENAI_API_KEY=your-key-here

# Run the pipeline
python rag_pipeline.py
```

## Output Format

```json
{
  "summary": "Revenue grew 15% YoY in Q4 2024, reaching $5.9M...",
  "key_metric": "Revenue",
  "metric_value": "$5.9M",
  "trend": "up",
  "anomalies": ["Churn spike in Q1 offset by strong enterprise renewals"],
  "recommended_action": "Prioritize enterprise retention programs heading into Q1 2025.",
  "confidence_score": 0.92,
  "sources": ["doc_3", "doc_4"],
  "hallucination_risk": false
}
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | FAISS |
| LLM | GPT-4o-mini via function calling |
| Orchestration | LangChain |
| Output | Structured JSON → Tableau / Power BI |

## Skills Demonstrated

- RAG pipeline design and deployment
- Embedding-based semantic retrieval
- LLM structured function calling
- Hallucination detection and safety guardrails
- Production-ready output formatting
