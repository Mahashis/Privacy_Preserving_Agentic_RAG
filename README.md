# Privacy-Preserving Agentic RAG

A modular repository for a hybrid local-and-cloud Agentic RAG pipeline with guaranteed PII protection.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      User Question                               │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  LOCAL: Query Expansion (qwen3:14b)                             │
│  - Splits complex questions into 3-5 focused sub-queries        │
│  - Includes step-back generic policy queries                    │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  LOCAL: Hybrid Retrieval (ChromaDB + BM25 with RRF)             │
│  - Dense (semantic) + Sparse (BM25) retrieval per sub-query     │
│  - Reciprocal Rank Fusion (RRF) combines results per query      │
│  - Round-robin interleaving across sub-queries for diversity    │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  LOCAL: Retrieval Grading (Circuit Breaker)                     │
│  - LLM judges if context is sufficient                          │
│  - Max 1 retry with query rewriting if insufficient             │
└──────────────────────────┬──────────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│  LOCAL: Query Routing (Cost Optimization)                       │
│  - Simple factual → Local-only path (no cloud)                  │
│  - Complex multi-hop → Cloud path with PII masking              │
└──────────────────────────┬──────────────────────────────────────┘
                    ┌──────┴──────┐
                    ▼             ▼
         ┌─────────────────┐ ┌────────────────────────────────────────┐
         │ LOCAL-ONLY PATH │ │ CLOUD PATH (with PII Protection)       │
         │                 │ │                                        │
         │ • Local LLM     │ │ 1. LOCAL: PII Masking (qwen3:14b)      │
         │   answers       │ │    - Detects 12+ PII types             │
         │   directly      │ │    - Replaces with [TYPE_N] tokens     │
         │ • No cloud cost │ │    - Returns masked context + mapping  │
         │ • Zero PII risk │ │ 2. CLOUD: Synthesis (Nemotron-3/Gemini)│
         │ • Privacy audit │ │    - Receives ONLY masked context      │
         │   shows local   │ │    - Generates answer with tokens      │
         └─────────────────┘ │ 3. LOCAL: De-anonymization             │
                             │    - Deterministic token replacement   │
                             │ 4. Zero-PII Fast Path: skip unmasking  │
                             │    if no PII detected                  │
                             └────────────────────────────────────────┘
                    ┌──────┴──────┐
                    ▼             ▼
         ┌─────────────────────────────────────────────────────────┐
         │  OUTPUT: Answer + Privacy Audit Panel + LLM Traces      │
         └─────────────────────────────────────────────────────────┘
```

## Folder Structure

```
privacy-agentic-rag/
├── data/                   # Sample PDFs (mock HR policies, legal contracts)
├── chroma_db/              # Local persistent vector database (auto-generated)
├── src/
│   ├── __init__.py
│   ├── config_loader.py    # Configuration management (config.json + hot-reload)
│   ├── trace_capture.py    # OpenLLMetry trace capture with buffer management
│   ├── ingest.py           # PDF chunking + local embeddings
│   ├── graph.py            # LangGraph workflow with query expansion, hybrid retrieval, routing
│   └── prompts.py          # All prompt templates (expansion, retrieval, PII, routing, grading)
├── app.py                  # Streamlit UI with Privacy Audit, Trace Buffer, Config Reload
├── config.json             # Central configuration (models, paths, PII types, providers)
├── .env.example            # Template for cloud API keys
├── .gitignore              # Excludes .env, chroma_db, __pycache__
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── PIPELINE_ARCHITECTURE.md # Detailed pipeline docs with Mermaid diagrams
```

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running locally
   ```bash
   # Install Ollama from https://ollama.ai
   ollama pull qwen3:14b
   ollama pull nomic-embed-text
   ```
3. **Cloud API Key** (choose one):
   - NVIDIA Nemotron-3 Ultra: https://build.nvidia.com/ (recommended default)
   - Google Gemini: https://makersuite.google.com/app/apikey
   - OpenAI: https://platform.openai.com/api-keys

## Quick Start

### 1. Clone and Install

```bash
cd privacy-agentic-rag
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY or OPENAI_API_KEY
```

### 3. Add Documents

Place PDF files in the `data/` directory:
```bash
mkdir -p data
# Copy your PDF files to data/
```

### 4. Ingest Documents

```bash
python src/ingest.py
```

This will:
- Load all PDFs from `data/`
- Split into overlapping chunks (1000 chars, 200 overlap - configurable in `config.json`)
- Generate embeddings using `nomic-embed-text` via Ollama
- Store in local ChromaDB at `chroma_db/`

### 5. Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### UI Features

| Feature | Location | Description |
|---------|----------|-------------|
| **System Status** | Sidebar | Ollama health, model availability, cloud provider status |
| **Trace Buffer Monitor** | Sidebar | Real-time span buffer usage (auto-trims at 1000 spans) |
| **Config Reload** | Sidebar → Configuration | Hot-reload `config.json` without app restart |
| **Document Ingestion** | Sidebar → Document Ingestion | Upload PDFs + ingest with automatic BM25 cache reset |
| **Privacy Audit Panel** | Main area (expandable) | PII detected, tokens used, models per step |
| **LLM Traces** | Main area (expandable) | OpenLLMetry spans with tokens, duration, model info |

### 5. Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Usage

1. **Enter a question** about your documents
2. **Click "Query"** - the system will:
   - Expand query into focused sub-queries (with step-back policy queries)
   - Retrieve relevant chunks via hybrid search (ChromaDB + BM25 with RRF)
   - Grade retrieval quality (circuit breaker: max 1 rewrite retry)
   - Route to local-only or cloud path based on complexity
   - **If Cloud Path:**
     - Mask PII using local LLM (qwen3:14b) → tokens like [PERSON_1], [EMAIL_1]
     - Send masked context to cloud LLM (Nemotron-3 Ultra / Gemini / GPT)
     - Deterministically restore PII locally (Zero-PII Fast Path if no PII)
   - **If Local Path:** Answer directly with local LLM
   - Display answer + privacy audit + LLM traces
3. **Expand "Privacy Audit Panel"** to see:
   - What PII was detected and masked (or "Zero-PII Fast Path")
   - Tokens used for masking
   - Models used at each step (local masking, cloud synthesis, embedding)
   - Search queries used, chunks retrieved
4. **Expand "LLM Traces"** for OpenLLMetry spans with token counts and durations

## Privacy Guarantees

| Data | Location | Cloud Exposure |
|------|----------|----------------|
| Raw documents | Local only | ❌ Never |
| Embeddings | Local ChromaDB | ❌ Never |
| Raw PII values | Local only | ❌ Never |
| PII detection/masking | Local (qwen3:14b) | ❌ Never |
| **Masked context** | **Sent to cloud** | ✅ **Tokenized only** |
| Cloud answer | Received from cloud | ✅ Tokens only |
| Final answer | Local restored | ❌ Never sent |
| Query expansion/routing | Local (qwen3:14b) | ❌ Never |
| Retrieval grading | Local (qwen3:14b) | ❌ Never |

**Zero-PII Fast Path**: If no PII is detected in retrieved context, the cloud synthesis result is returned directly without de-anonymization overhead.

## Customization

All configuration is centralized in `config.json` at the project root:

```json
{
  "paths": { "data_dir", "chroma_dir", "src_dir" },
  "ingestion": { "embedding_model", "chunk_size", "chunk_overlap", "text_splitter_separators" },
  "retrieval": { "top_k", "expansion_top_k", "embedding_model" },
  "models": { "local_llm_model", "cloud_llm_model", "embedding_model" },
  "cloud_providers": { "gemini", "nvidia", "openai" with priority order, models, API keys },
  "pii_masking": { "entity_types", "token_format", "output_format" },
  "streamlit": { "page_title", "page_icon", "layout", "ollama_base_url" }
}
```

### Change Models
Edit `config.json`:
```json
"models": {
  "local_llm_model": "qwen3:14b",
  "cloud_llm_model": "nvidia/nemotron-3-ultra-550b-a55b",
  "embedding_model": "nomic-embed-text"
}
```

### Adjust Chunking
Edit `config.json`:
```json
"ingestion": { "chunk_size": 1000, "chunk_overlap": 200 }
```

### Modify Retrieval
Edit `config.json`:
```json
"retrieval": { "top_k": 5, "expansion_top_k": 4 }
```

### Add PII Types
Edit `config.json`:
```json
"pii_masking": {
  "entity_types": ["PERSON", "EMAIL", "PHONE", "ADDRESS", ...],
  "token_format": "[{TYPE}_{N}]"
}
```

### Change Cloud Provider Priority
Edit `config.json` - order in `cloud_providers` determines priority:
```json
"cloud_providers": {
  "nvidia": { ... },  // checked first
  "gemini": { ... },  // checked second
  "openai": { ... }   // checked third
}
```

**Hot-Reload**: After editing `config.json`, click "🔄 Reload Config" in the Streamlit sidebar (Configuration section) to apply changes without restarting the app.

## Continuous Operation Features

The system includes automatic reset mechanisms for long-running deployments:

| Feature | Component | Trigger | Purpose |
|---------|-----------|---------|---------|
| **Trace Buffer Auto-Trim** | `src/trace_capture.py` | On each span export | Prevents memory leaks - keeps max 1000 spans (configurable) |
| **BM25 Cache Reset** | `src/graph.py` + `app.py` | After document ingestion | New documents immediately searchable without restart |
| **Config Hot-Reload** | `src/config_loader.py` + `app.py` | Manual button in UI | Apply `config.json` changes without app restart |
| **Trace Buffer Monitoring** | `app.py` sidebar | Continuous display | Real-time buffer usage % for ops visibility |

### Programmatic Access

```python
# Trace buffer management
from src.trace_capture import get_buffer_stats, set_max_buffer_size
stats = get_buffer_stats()  # {'current_size': 45, 'max_size': 1000, 'usage_percent': 4.5}
set_max_buffer_size(2000)   # Adjust limit (min 100)

# BM25 cache invalidation
from src.graph import reset_bm25_retriever
reset_bm25_retriever()      # Called automatically after ingestion

# Config reload
from src.config_loader import reload_config
reload_config()             # Called via "🔄 Reload Config" button in UI
```

These mechanisms ensure the application can run continuously without manual intervention or memory growth issues.

## Troubleshooting

### "Ollama not running"
```bash
ollama serve
```

### "Model not found"
```bash
ollama pull qwen3:14b
ollama pull nomic-embed-text
```

### "No PDF files found"
Add PDF files to `data/` directory and re-run `python src/ingest.py`

### "Vector database not found"
Run `python src/ingest.py` to create the ChromaDB

### "API key not set"
Add your API key to `.env` file

## License

MIT License - Feel free to use and modify for your projects.