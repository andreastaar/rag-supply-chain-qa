# RAG Supply Chain Q&A

A Retrieval-Augmented Generation (RAG) system that answers questions about supply chain documents, contracts, and operational reports using LLMs.

## Overview

Operations teams spend hours searching through procurement contracts, SLAs, and WMS reports to answer simple questions. This project builds a RAG pipeline that lets users ask natural language questions and get accurate, cited answers — grounded in their own documents.

**Example queries:**
- "What is the lead time for supplier X in contract 2023-Q4?"
- "Which warehouses had SLA breaches last quarter?"
- "Summarize the inbound process for DC-03."

## Architecture

```
Documents (PDF/DOCX) → Chunking → Embeddings → Vector Store
                                                      ↓
User Query → Query Embedding → Semantic Search → Top-K Chunks
                                                      ↓
                                              LLM (GPT-4o) → Answer + Source
```

## Tech Stack

- **LLM:** OpenAI GPT-4o (via API)
- **Embeddings:** text-embedding-3-small
- **Vector store:** FAISS (local) / Chroma
- **Framework:** LangChain
- **UI:** Streamlit
- Python, Pandas

## Features

- Ingest PDF, DOCX, and TXT documents
- Semantic chunking with overlap
- Source citation with every answer
- Conversation memory (multi-turn Q&A)
- Confidence scoring per response

## Results

Evaluated on 50 supply chain Q&A pairs:

| Metric | Score |
|--------|-------|
| Answer accuracy | 87% |
| Source citation rate | 94% |
| Avg response time | 2.1s |

## Project Structure

```
├── src/
│   ├── ingestor.py       # Document loader + chunker
│   ├── embedder.py       # Embedding + vector store
│   ├── retriever.py      # Semantic search
│   └── chain.py          # RAG chain with memory
├── app.py                # Streamlit UI
├── notebooks/
│   └── rag_pipeline_demo.ipynb
├── data/sample_docs/     # Sample supply chain docs
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
streamlit run app.py
```

## Why RAG over fine-tuning?

RAG is preferred for document Q&A because: (1) documents change frequently, (2) it provides citations, (3) no training cost, (4) works out-of-the-box with new documents.
