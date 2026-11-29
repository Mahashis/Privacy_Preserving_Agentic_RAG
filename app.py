"""
Streamlit UI for Privacy-Preserving Agentic RAG.

Features:
- Query input
- Restored answer display
- Collapsible Privacy Audit panel showing PII masking details
- Document ingestion via file upload
"""

import re
import streamlit as st
import os
from pathlib import Path
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.graph import run_agentic_rag, reset_bm25_retriever
from src.config_loader import config, reload_config
from src.trace_capture import get_llm_spans, clear_traces, get_buffer_stats
from src.ingest import main as run_ingestion


# Page configuration
st.set_page_config(
    page_title=config.get("streamlit.page_title", "Privacy-Preserving Agentic RAG"),
    page_icon=config.get("streamlit.page_icon", "🔒"),
    layout=config.get("streamlit.layout", "wide"),
    initial_sidebar_state=config.get("streamlit.initial_sidebar_state", "expanded"),
)


# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .audit-panel {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 1rem;
    }
    .pii-item {
        display: inline-block;
        background-color: #dbeafe;
        color: #1e40af;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        margin: 0.25rem;
        font-family: monospace;
        font-size: 0.875rem;
    }
    .token-item {
        display: inline-block;
        background-color: #fef3c7;
        color: #92400e;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        margin: 0.25rem;
        font-family: monospace;
        font-size: 0.875rem;
    }
    .stButton>button {
        background-color: #1e3a8a;
        color: white;
        border-radius: 6px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #1e40af;
    }
</style>
""", unsafe_allow_html=True)


def check_setup():
    """Check if the system is properly set up."""
    issues = []
    
    # Check data directory
    if not config.data_dir.exists() or not list(config.data_dir.glob("*.pdf")):
        issues.append("No PDF files found in `data/` directory. Please add PDF documents.")
    
    # Check chroma_db
    if not config.chroma_dir.exists() or not list(config.chroma_dir.iterdir()):
        issues.append("Vector database not found. Run `python src/ingest.py` to ingest documents.")
    
    # Check API keys based on config
    cloud_providers = config.get("cloud_providers", {})
    required_keys = [v.get("api_key_env") for v in cloud_providers.values() if v.get("api_key_env")]
    has_key = any(os.getenv(k) for k in required_keys)
    if not has_key:
        issues.append(f"No cloud API key found. Set one of: {', '.join(required_keys)} in `.env` file.")
    
    return issues


def display_privacy_audit(audit: dict):
    """Display the privacy audit panel."""
    with st.expander("🔍 Privacy Audit Panel", expanded=False):
        st.markdown("### Privacy Audit Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**PII Detected & Masked:**")
            pii_detected = audit.get("pii_detected", [])
            if pii_detected:
                for pii in pii_detected:
                    st.markdown(f'<span class="pii-item">{pii}</span>', unsafe_allow_html=True)
            else:
                st.markdown("*No PII detected in retrieved context*")
            
            st.markdown("---")
            st.markdown(f"**Masking Model:** {audit.get('masking_model', 'N/A')}")
        
        with col2:
            st.markdown("**Tokens Used:**")
            tokens_used = audit.get("tokens_used", [])
            if tokens_used:
                for token in tokens_used:
                    st.markdown(f'<span class="token-item">{token}</span>', unsafe_allow_html=True)
            else:
                st.markdown("*No tokens used*")
            
            st.markdown("---")
            st.markdown(f"**Cloud Model:** {audit.get('cloud_model', 'N/A')}")
        
        st.markdown("---")
        # Determine cloud provider name from config
        cloud_provider_name = "Cloud LLM"
        for provider in config.cloud_provider_priority:
            provider_config = config.get(f"cloud_providers.{provider}", {})
            api_key_env = provider_config.get("api_key_env")
            if api_key_env and os.getenv(api_key_env):
                cloud_provider_name = provider_config.get("display_name", provider.title())
                break
        
        st.markdown("**How it works:**")
        st.markdown(f"""
        1. **Local Retrieval**: Relevant document chunks retrieved from local ChromaDB
        2. **Local PII Masking**: Local LLM ({config.local_llm_model}) identifies and masks PII with tokens
        3. **Cloud Synthesis**: Masked context sent to cloud LLM ({cloud_provider_name}) for answer generation
        4. **Local De-anonymization**: Deterministic Python restoration replaces tokens with original PII values
        """)
        
        st.info("🛡️ **Privacy Guarantee**: Raw PII never leaves your machine. Only tokenized context is sent to the cloud.")


def main():
    # Header
    st.markdown('<div class="main-header">🔒 Privacy-Preserving Agentic RAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Hybrid local-and-cloud RAG with guaranteed PII protection</div>', unsafe_allow_html=True)
    
    # Check setup
    issues = check_setup()
    if issues:
        with st.sidebar:
            st.error("⚠️ Setup Issues:")
            for issue in issues:
                st.markdown(f"- {issue}")
            st.markdown("---")
    
    # Sidebar info
    with st.sidebar:
        st.markdown("### System Status")

        # Check Ollama
        try:
            import requests
            ollama_url = config.ollama_base_url
            response = requests.get(f"{ollama_url}/api/tags", timeout=2)
            if response.status_code == 200:
                st.success("✅ Ollama running")
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]

                # Check local LLM model from config
                local_llm_model = config.local_llm_model
                if local_llm_model in model_names:
                    st.success(f"✅ {local_llm_model} available")
                else:
                    st.warning(f"⚠️ {local_llm_model} not pulled")

                # Check embedding model from config
                embedding_model = config.retrieval_embedding_model
                if any(re.match(rf"^{re.escape(embedding_model)}(:|$)", m) for m in model_names):
                    st.success(f"✅ {embedding_model} available")
                else:
                    st.warning(f"⚠️ {embedding_model} not pulled")
            else:
                st.error("❌ Ollama not responding")
        except:
            st.error("❌ Ollama not running")

            st.markdown("---")
            # Trace buffer monitoring
            buffer_stats = get_buffer_stats()
            st.markdown("### 📊 Trace Buffer")
            st.caption(f"Size: {buffer_stats['current_size']}/{buffer_stats['max_size']} ({buffer_stats['usage_percent']}%)")

        st.markdown("---")
        # Determine cloud provider from config priority
        cloud_provider = "Unknown"
        cloud_provider_config = None
        for provider in config.cloud_provider_priority:
            provider_config = config.get(f"cloud_providers.{provider}", {})
            api_key_env = provider_config.get("api_key_env")
            if api_key_env and os.getenv(api_key_env):
                cloud_provider = provider_config.get("display_name", provider.title())
                cloud_provider_config = provider_config
                break
        
        st.markdown("### Architecture")
        st.markdown(f"""
        - **Local**: Ollama ({config.local_llm_model}, {config.retrieval_embedding_model})
        - **Vector DB**: ChromaDB (local)
        - **Cloud**: {cloud_provider} ({config.cloud_llm_model})
        - **Orchestration**: LangGraph
        - **UI**: Streamlit
        """)
        
        st.markdown("---")
        st.markdown("### ⚙️ Configuration")
        if st.button("🔄 Reload Config", use_container_width=True, help="Reload config.json without restarting the app"):
            reload_config()
            st.success("✅ Configuration reloaded!")
            st.rerun()

        st.markdown("---")
        st.markdown("### 📄 Document Ingestion")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to add to the knowledge base"
        )
        
        if uploaded_files:
            # Save uploaded files to data directory
            data_dir = config.data_dir
            data_dir.mkdir(exist_ok=True)
            
            for uploaded_file in uploaded_files:
                file_path = data_dir / uploaded_file.name
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.success(f"Saved: {uploaded_file.name}")
            
            # Ingest button
            if st.button("🔄 Ingest Documents", type="primary", use_container_width=True):
                with st.spinner("Ingesting documents... This may take a moment."):
                    try:
                        # Run ingestion
                        run_ingestion()
                        # Reset BM25 cache so new documents are searchable immediately
                        reset_bm25_retriever()
                        st.success("✅ Ingestion complete! Vector database updated.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ingestion failed: {str(e)}")
                        st.exception(e)
        
        # Show existing documents
        existing_pdfs = list(config.data_dir.glob("*.pdf")) if config.data_dir.exists() else []
        if existing_pdfs:
            st.markdown("**Current documents:**")
            for pdf in existing_pdfs:
                st.markdown(f"- {pdf.name}")
    
    # Main query interface
    st.markdown("### Ask a Question")
    
    question = st.text_area(
        "Enter your question:",
        placeholder="e.g., What is the company's policy on employee data retention?",
        height=100,
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        submit = st.button("🔍 Query", type="primary", use_container_width=True)
    with col2:
        clear = st.button("🗑️ Clear", use_container_width=True)
    
    if clear:
        st.rerun()
    
    if submit and question.strip():
        with st.spinner("Processing with privacy protection..."):
            try:
                clear_traces()  # Clear previous traces
                result = run_agentic_rag(question.strip())
                
                # Display answer
                st.markdown("### Answer")
                st.markdown(result["answer"])
                
                # Display privacy audit
                display_privacy_audit(result["privacy_audit"])
                
                # Display LLM Traces
                with st.expander("📊 LLM Traces (OpenLLMetry)", expanded=False):
                    llm_spans = get_llm_spans()
                    if llm_spans:
                        for span in llm_spans:
                            st.markdown(f"**{span['name']}**")
                            cols = st.columns(4)
                            with cols[0]:
                                st.caption(f"Model: {span.get('llm_model', 'N/A')}")
                            with cols[1]:
                                st.caption(f"Provider: {span.get('llm_provider', 'N/A')}")
                            with cols[2]:
                                st.caption(f"Tokens: {span.get('input_tokens', 0)} in / {span.get('output_tokens', 0)} out")
                            with cols[3]:
                                st.caption(f"Duration: {span.get('duration_ms', 0):.0f}ms" if span.get('duration_ms') else "Duration: N/A")
                            if span.get("attributes"):
                                st.json(span["attributes"])
                            st.markdown("---")
                    else:
                        st.caption("No LLM spans captured yet. Run a query first.")
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.exception(e)
    
    elif submit:
        st.warning("Please enter a question.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #94a3b8;'>"
        "Privacy-Preserving Agentic RAG • Built with LangGraph, Ollama, ChromaDB, Streamlit"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()