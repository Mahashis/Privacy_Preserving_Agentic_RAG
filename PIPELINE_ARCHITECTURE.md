# Privacy-Preserving Agentic RAG - Pipeline Architecture

## Mermaid Flowchart

```mermaid
flowchart TD
    %% User Interaction
    User[("👤 User Question")] --> Ingest{{"📄 Document Ingestion"}}
    
    %% Ingestion Pipeline
    Ingest --> PDFLoad["📚 Load PDFs from data/"]
    PDFLoad --> TextSplit["✂️ Split into chunks\n(chunk_size=1000, overlap=200)"]
    TextSplit --> Embed["🔢 Generate embeddings\n(nomic-embed-text via Ollama)"]
    Embed --> ChromaDB[("🗄️ Store in ChromaDB\nchroma_db/")]
    
    %% Query Pipeline - Entry
    User --> ExpandQueries["🔄 Query Expansion\n(qwen3:14b via Ollama)\n3-5 sub-queries + step-back"]
    ExpandQueries --> Retrieve["🔍 Hybrid Retrieval per Sub-Query"]
    ChromaDB -.-> Retrieve
    
    %% Hybrid Retrieval
    Retrieve --> DenseRetrieval["📊 Dense Retrieval\n(ChromaDB semantic search)"]
    Retrieve --> SparseRetrieval["📋 Sparse Retrieval\n(BM25 keyword search)"]
    DenseRetrieval --> RRF["⚖️ Reciprocal Rank Fusion\n(RRF k=60 per sub-query)"]
    SparseRetrieval --> RRF
    RRF --> RoundRobin["🔀 Round-Robin Interleave\nAcross sub-queries"]
    RoundRobin --> Grading["📝 Retrieval Grading\n(Circuit breaker: max 1 retry)"]
    
    %% Grading Decision
    Grading -->|Insufficient| RewriteQuery["✏️ Rewrite Query\n(qwen3:14b)\nBroader queries"]
    RewriteQuery --> Retrieve
    Grading -->|Sufficient| Routing["🚦 Query Routing\n(qwen3:14b)\nLocal vs Cloud"]
    
    %% Two Paths
    Routing -->|Simple Factual| LocalPath["🏠 Local-Only Path"]
    Routing -->|Complex Multi-hop| CloudPath["☁️ Cloud Path"]
    
    %% Local Path
    LocalPath --> LocalAnswer["💬 Local LLM Answer\n(qwen3:14b)\nNo cloud, no masking"]
    LocalAnswer --> PrivacyAuditLocal["📊 Privacy Audit\n(route=local_only)"]
    
    %% Cloud Path
    CloudPath --> MaskPII["🛡️ Local PII Masking\n(qwen3:14b via Ollama)\n12+ entity types → [TYPE_N]"]
    MaskPII --> StructuredOutput["📋 Structured PII Extraction\nJSON array: value + type"]
    StructuredOutput --> MaskedContext["📝 Masked Context"]
    StructuredOutput --> PIIMap["🔐 PII Mapping Dict"]
    
    MaskedContext --> CloudSynthesis["☁️ Cloud LLM Synthesis\n(Nemotron-3/Gemini/GPT)\nReceives ONLY masked context"]
    CloudSynthesis --> CloudAnswer["💬 Cloud Answer (with tokens)"]
    
    %% Zero-PII Fast Path Decision
    CloudAnswer --> ZeroPIICheck{"🔍 Any PII\nDetected?"}
    ZeroPIICheck -->|No PII| FastPath["⚡ Zero-PII Fast Path\nSkip de-anonymization"]
    ZeroPIICheck -->|PII Found| Deanonymize["🔓 Local De-anonymization\nDeterministic token replacement"]
    
    FastPath --> PrivacyAuditCloud["📊 Privacy Audit\n(pii_detected=[])"]
    Deanonymize --> FinalAnswer["✅ Final Answer (restored PII)"]
    FinalAnswer --> PrivacyAuditCloud
    
    %% Merge Paths
    PrivacyAuditLocal --> Output["📤 Output: Answer + Audit + Traces"]
    PrivacyAuditCloud --> Output
    Output --> User
    
    %% Continuous Operation Features
    subgraph ContinuousOps ["🔄 Continuous Operation Features"]
        TraceBuffer["📊 Trace Buffer\nAuto-trim at 1000 spans"]
        BM25Cache["🔄 BM25 Cache Reset\nAfter ingestion"]
        ConfigReload["⚙️ Config Hot-Reload\nFrom config.json"]
    end
    
    CloudSynthesis -.-> TraceBuffer
    Ingest -.-> BM25Cache
    ConfigReload -.-> Output
    
    %% Styling
    classDef local fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    classDef cloud fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    classDef data fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    classDef user fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef audit fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef decision fill:#fef3c7,stroke:#92400e,stroke-width:2px,stroke-dasharray: 5 5
    classDef continuous fill:#f5f5f5,stroke:#757575,stroke-width:1px,stroke-dasharray: 3 3
    
    class Ingest,PDFLoad,TextSplit,Embed,ChromaDB,ExpandQueries,DenseRetrieval,SparseRetrieval,RRF,RoundRobin,Grading,RewriteQuery,Routing,LocalPath,LocalAnswer,MaskPII,StructuredOutput,MaskedContext,PIIMap,Deanonymize,FinalAnswer,ZeroPIICheck,FastPath local
    class CloudSynthesis,CloudAnswer cloud
    class User data
    class PrivacyAuditLocal,PrivacyAuditCloud audit
    class Grading,RewriteQuery,Routing,ZeroPIICheck decision
    class TraceBuffer,BM25Cache,ConfigReload continuous
```

## Pipeline Stages

### 1. Document Ingestion (Local Only)
| Step | Description | Config |
|------|-------------|--------|
| Load PDFs | Load all PDFs from `data/` directory | `paths.data_dir` |
| Text Splitting | RecursiveCharacterTextSplitter with overlap | `ingestion.chunk_size`, `ingestion.chunk_overlap`, `ingestion.text_splitter_separators` |
| Embeddings | nomic-embed-text via Ollama | `ingestion.embedding_model` |
| Vector Store | ChromaDB persistent storage | `paths.chroma_dir` |

**Post-Ingestion**: BM25 retriever cache is automatically reset for immediate searchability of new documents.

### 2. Query Pipeline

#### Stage 1: Query Expansion (Local)
- LLM (qwen3:14b) splits complex question into 3-5 focused sub-queries
- Always includes step-back generic policy query
- Returns JSON array of search queries
- Config: `models.local_llm_model`, prompt: `QUERY_EXPANSION_PROMPT`

#### Stage 2: Hybrid Retrieval (Local)
- **Dense**: ChromaDB semantic search (nomic-embed-text embeddings)
- **Sparse**: BM25 keyword search (cached, rebuilt from ChromaDB on first use)
- **Fusion**: Reciprocal Rank Fusion (RRF, k=60) per sub-query
- **Deduplication**: Round-robin interleaving across sub-queries
- Config: `retrieval.top_k`, `retrieval.expansion_top_k`, `retrieval.embedding_model`

#### Stage 3: Retrieval Grading + Circuit Breaker (Local)
- LLM judges if retrieved context is sufficient
- **Circuit Breaker**: Max 1 retry with query rewriting if insufficient
- Config: `models.local_llm_model`, prompt: `GRADE_RETRIEVAL_PROMPT`

#### Stage 4: Query Routing (Local - Cost Optimization)
- LLM classifies query: `local` (simple factual) vs `cloud` (complex multi-hop)
- **Local Path**: Direct answer with local LLM, no cloud call, no masking
- **Cloud Path**: Full PII masking → cloud synthesis → de-anonymization
- Config: `models.local_llm_model`, prompt: `ROUTE_QUERY_PROMPT`

#### Stage 5a: Local-Only Path
- Local LLM answers directly from retrieved context
- Zero cloud cost, zero PII risk
- Privacy audit shows `route: "local_only"`

#### Stage 5b: Cloud Path - PII Masking (Local)
- Local LLM extracts PII entities (12+ types from config)
- Deterministic masking: `[TYPE_N]` format from `pii_masking.token_format`
- Returns masked context + PII mapping dictionary
- Config: `models.local_llm_model`, `pii_masking.entity_types`, `pii_masking.token_format`

#### Stage 5c: Cloud Synthesis
- Sends ONLY masked context to cloud LLM
- Provider priority from `cloud_providers` order (NVIDIA → Gemini → OpenAI)
- Raw PII never leaves local machine
- Config: `models.cloud_llm_model`, `cloud_providers`

#### Stage 5d: Zero-PII Fast Path / De-anonymization
- **If no PII detected**: Return cloud answer directly (fast path)
- **If PII found**: Deterministic token replacement (sorted by length desc)
- Config: `models.local_llm_model` (for de-anonymization prompt)

### 3. Privacy Audit Panel
- Shows detected PII, tokens used, models at each step
- Search queries used, chunks retrieved
- Visual confirmation of privacy protection
- **LLM Traces**: OpenLLMetry spans with token counts, durations, model info

## Data Flow Guarantees

| Data Type | Location | Cloud Exposure |
|-----------|----------|----------------|
| Raw documents | Local only | ❌ Never |
| Embeddings | Local ChromaDB | ❌ Never |
| Raw PII values | Local only | ❌ Never |
| PII detection/masking | Local (qwen3:14b) | ❌ Never |
| Query expansion/routing | Local (qwen3:14b) | ❌ Never |
| Retrieval grading | Local (qwen3:14b) | ❌ Never |
| **Masked context** | **Sent to cloud** | ✅ **Tokenized only** |
| Cloud answer | Received from cloud | ✅ Tokens only |
| Final answer | Local restored | ❌ Never sent |

**Zero-PII Fast Path**: If no PII is detected in retrieved context, the cloud synthesis result is returned directly without de-anonymization overhead.

## Configuration Reference

All configurable parameters are in `config.json` at the project root. **Hot-reload supported** - edit `config.json` and click "🔄 Reload Config" in Streamlit sidebar.

```json
{
  "paths": {
    "data_dir": "data",
    "chroma_dir": "chroma_db",
    "src_dir": "src"
  },
  "ingestion": {
    "embedding_model": "nomic-embed-text",
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "text_splitter_separators": ["\n\n", "\n", " ", ""]
  },
  "retrieval": {
    "top_k": 5,
    "expansion_top_k": 4,
    "embedding_model": "nomic-embed-text"
  },
  "models": {
    "local_llm_model": "qwen3:14b",
    "cloud_llm_model": "nvidia/nemotron-3-ultra-550b-a55b",
    "embedding_model": "nomic-embed-text"
  },
  "cloud_providers": {
    "nvidia": {
      "model": "nvidia/nemotron-3-ultra-550b-a55b",
      "api_key_env": "NVIDIA_API_KEY",
      "base_url": "https://integrate.api.nvidia.com/v1",
      "display_name": "NVIDIA Nemotron-3 Ultra",
      "temperature": 0
    },
    "gemini": {
      "model": "gemini-1.5-flash",
      "api_key_env": "GEMINI_API_KEY",
      "display_name": "Google Gemini",
      "temperature": 0
    },
    "openai": {
      "model": "gpt-4o-mini",
      "api_key_env": "OPENAI_API_KEY",
      "display_name": "OpenAI GPT",
      "temperature": 0
    }
  },
  "pii_masking": {
    "entity_types": [
      "PERSON", "EMAIL", "PHONE", "ADDRESS", "SSN",
      "CREDIT_CARD", "BANK_ACCOUNT", "MEDICAL_RECORD",
      "IP_ADDRESS", "LICENSE_PLATE", "PASSPORT", "DRIVER_LICENSE"
    ],
    "token_format": "[{TYPE}_{N}]",
    "output_format": "json"
  },
  "streamlit": {
    "page_title": "Privacy-Preserving Agentic RAG",
    "page_icon": "🔒",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
    "ollama_base_url": "http://localhost:11434"
  }
}
```

### Key Configuration Notes

| Parameter | Purpose | Default |
|-----------|---------|---------|
| `cloud_providers` order | Priority for API key selection (first with valid key wins) | NVIDIA → Gemini → OpenAI |
| `retrieval.expansion_top_k` | BM25 retriever k and per-sub-query retrieval | 4 |
| `pii_masking.token_format` | Token template, uses `{TYPE}` and `{N}` | `[{TYPE}_{N}]` |
| `pii_masking.entity_types` | PII types to detect (must match prompt definitions) | 12 types |
| `streamlit.ollama_base_url` | Ollama server URL for health checks | `http://localhost:11434` |

## Continuous Operation Features

The system includes automatic reset mechanisms for long-running deployments:

| Feature | Component | Trigger | Purpose |
|---------|-----------|---------|---------|
| **Trace Buffer Auto-Trim** | `src/trace_capture.py` | On each span export | Prevents memory leaks - keeps max 1000 spans (configurable via `set_max_buffer_size()`) |
| **BM25 Cache Reset** | `src/graph.py` + `app.py` | After document ingestion | New documents immediately searchable without restart |
| **Config Hot-Reload** | `src/config_loader.py` + `app.py` | Manual button in UI | Apply `config.json` changes without app restart |
| **Trace Buffer Monitoring** | `app.py` sidebar | Continuous display | Real-time buffer usage % for ops visibility |

### Trace Buffer Management
```python
from src.trace_capture import get_buffer_stats, set_max_buffer_size

# Check current usage
stats = get_buffer_stats()
# {'current_size': 45, 'max_size': 1000, 'usage_percent': 4.5}

# Adjust limit (min 100)
set_max_buffer_size(2000)
```

### BM25 Cache Invalidation
```python
from src.graph import reset_bm25_retriever
reset_bm25_retriever()  # Called automatically after ingestion
```

### Config Reload
```python
from src.config_loader import reload_config
reload_config()  # Called via "🔄 Reload Config" button in UI
```

These mechanisms ensure the application can run continuously without manual intervention or memory growth issues.