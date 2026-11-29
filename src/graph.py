"""
LangGraph workflow for Privacy-Preserving Agentic RAG.

Defines the stateful workflow: local retrieval -> local PII masking (local LLM with structured output)
-> cloud LLM synthesis -> deterministic local de-anonymization.
"""

import os
import logging
from pathlib import Path
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_ollama import OllamaLLM
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from itertools import zip_longest

from .trace_capture import get_traces, clear_traces, get_llm_spans
import openlit
from opentelemetry import trace

openlit.init(disable_metrics=True, disable_events=True, capture_message_content=False)
tracer = trace.get_tracer(__name__)

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

from .prompts import (
    RETRIEVAL_QUERY_PROMPT,
    PII_EXTRACTION_PROMPT,
    CLOUD_SYNTHESIS_PROMPT,
    QUERY_EXPANSION_PROMPT,
    GRADE_RETRIEVAL_PROMPT,
    ROUTE_QUERY_PROMPT,
    REWRITE_QUERY_PROMPT,
    LOCAL_ANSWER_PROMPT,
)
from .config_loader import config


class PIIMaskingResult(BaseModel):
    """Structured output for PII masking."""
    masked_text: str = Field(description="Text with PII replaced by tokens")
    pii_map: Dict[str, str] = Field(description="Mapping from token to original PII value")


class AgentState(TypedDict):
    """State for the Agentic RAG workflow."""
    question: str
    search_queries: List[str]
    retrieved_docs: List[str]
    masked_context: str
    pii_map: Dict[str, str]
    cloud_answer: str
    final_answer: str
    privacy_audit: Dict[str, Any]
    retry_count: int
    route_local: bool


# Global BM25 retriever (built once at startup from ChromaDB documents)
_bm25_retriever = None


def reset_bm25_retriever() -> None:
    """Reset the cached BM25 retriever - call after document ingestion to rebuild index."""
    global _bm25_retriever
    _bm25_retriever = None
    logger.info("BM25 retriever cache cleared - will rebuild on next query")


def get_vectorstore():
    """Get or create the ChromaDB vector store."""
    embeddings = OllamaEmbeddings(model=config.retrieval_embedding_model)
    return Chroma(
        persist_directory=str(config.chroma_dir),
        embedding_function=embeddings,
    )


def get_bm25_retriever():
    """Build BM25 retriever from all documents in ChromaDB (cached)."""
    global _bm25_retriever
    if _bm25_retriever is not None:
        return _bm25_retriever
    
    logger.info("Building BM25 retriever from ChromaDB documents...")
    vectorstore = get_vectorstore()
    
    # Get all documents from ChromaDB
    all_docs = vectorstore.get(include=["documents", "metadatas"])
    if not all_docs.get("documents"):
        logger.warning("No documents found in ChromaDB for BM25")
        return None
    
    # Convert to LangChain Documents
    from langchain_core.documents import Document
    documents = [
        Document(page_content=doc, metadata=meta or {})
        for doc, meta in zip(all_docs["documents"], all_docs.get("metadatas", [{}] * len(all_docs["documents"])))
    ]
    
    _bm25_retriever = BM25Retriever.from_documents(documents)
    _bm25_retriever.k = config.expansion_top_k
    logger.info(f"BM25 retriever built with {len(documents)} documents")
    return _bm25_retriever


def expand_queries_node(state: AgentState) -> AgentState:
    """Expand complex question into 2-3 focused search queries using local LLM."""
    with tracer.start_as_current_span("expand_queries"):
        logger.info(f"Expanding query: {state['question']}")
        local_llm = OllamaLLM(model=config.local_llm_model)
        
        prompt = ChatPromptTemplate.from_template(QUERY_EXPANSION_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({"question": state["question"]})
        logger.debug(f"Query expansion raw result: {result}")
        
        # Parse expanded queries - LLM may return array directly or object with "queries" key
        import json
        if isinstance(result, str):
            # Try to find JSON in the response
            text = result.strip()
            start = text.find('[')
            end = text.rfind(']')
            if start != -1 and end != -1 and end > start:
                try:
                    parsed = json.loads(text[start:end+1])
                except json.JSONDecodeError:
                    parsed = {}
            else:
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = {}
        else:
            parsed = result
        
        # Handle both formats: direct array or {"queries": [...]}
        if isinstance(parsed, dict) and "queries" in parsed:
            search_queries = parsed["queries"]
        elif isinstance(parsed, list):
            search_queries = parsed
        else:
            search_queries = []
        
        # Handle case where queries are objects with "query" key instead of strings
        cleaned_queries = []
        for q in search_queries:
            if isinstance(q, dict) and "query" in q:
                cleaned_queries.append(q["query"])
            elif isinstance(q, str):
                cleaned_queries.append(q)
        search_queries = cleaned_queries
        logger.info(f"Expanded queries: {search_queries}")
        
        # Fallback: if expansion fails, use original question
        if not search_queries or not isinstance(search_queries, list):
            search_queries = [state["question"]]
        
        return {
            **state,
            "search_queries": search_queries,
        }


def _rrf_fuse(dense_results: list, sparse_results: list, k: int = 60) -> list:
    """Reciprocal Rank Fusion to combine dense and sparse results."""
    from collections import defaultdict
    
    scores = defaultdict(float)
    
    # Dense results
    for rank, doc in enumerate(dense_results):
        scores[doc.page_content] += 1.0 / (k + rank + 1)
    
    # Sparse (BM25) results
    for rank, doc in enumerate(sparse_results):
        scores[doc.page_content] += 1.0 / (k + rank + 1)
    
    # Sort by combined score, return top-k
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in sorted_docs]


def retrieve_node(state: AgentState) -> AgentState:
    """Retrieve relevant documents using hybrid search (ChromaDB + BM25) with RRF,
    then round-robin interleave across sub-queries."""
    with tracer.start_as_current_span("retrieve"):
        logger.info(f"Retrieving documents for queries: {state['search_queries']}")
        vectorstore = get_vectorstore()
        dense_retriever = vectorstore.as_retriever(search_kwargs={"k": config.expansion_top_k})
        bm25_retriever = get_bm25_retriever()
        
        # Collect fused results per sub-query
        per_query_results = []
        
        for query in state["search_queries"]:
            # Dense (semantic) retrieval
            dense_docs = dense_retriever.invoke(query)
            logger.debug(f"Query '{query}' dense returned {len(dense_docs)} docs")
            
            # Sparse (BM25) retrieval
            sparse_docs = []
            if bm25_retriever:
                sparse_docs = bm25_retriever.invoke(query)
                logger.debug(f"Query '{query}' BM25 returned {len(sparse_docs)} docs")
            
            # Fuse with RRF per query
            fused_docs = _rrf_fuse(dense_docs, sparse_docs)
            per_query_results.append(fused_docs)
        
        # Round-robin interleave across sub-queries (zip_longest)
        all_docs = []
        seen_content = set()
        
        for docs_tuple in zip_longest(*per_query_results):
            for doc_content in docs_tuple:
                if doc_content and doc_content not in seen_content:
                    seen_content.add(doc_content)
                    all_docs.append(doc_content)
        
        logger.info(f"Total unique docs retrieved (hybrid RRF + round-robin): {len(all_docs)}")
        return {
            **state,
            "retrieved_docs": all_docs,
        }


def mask_pii_node(state: AgentState) -> AgentState:
    """Extract PII using local LLM, then deterministically mask with Python."""
    with tracer.start_as_current_span("mask_pii"):
        # Don't use format="json" - it causes the model to output object format
        # Instead, prompt explicitly asks for JSON array
        logger.info(f"Masking PII for {len(state['retrieved_docs'])} docs")
        local_llm = OllamaLLM(model=config.local_llm_model)
        
        # Combine retrieved docs
        context = "\n\n".join(state["retrieved_docs"])
        
        # Build entity types list from config for prompt
        entity_types = config.pii_entity_types
        entity_types_str = ", ".join(entity_types)
        
        # Use config for token format
        token_format = config.pii_token_format  # e.g., "[{TYPE}_{N}]"
        
        prompt = ChatPromptTemplate.from_template(PII_EXTRACTION_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({
            "context": context,
            "entity_types": entity_types_str,
        })
        logger.debug(f"PII extraction raw result: {result[:500] if isinstance(result, str) else result}")
        
        # Parse JSON array of objects with "value" and "type"
        pii_list = []
        import json
        if isinstance(result, str):
            text = result.strip()
            # Try to find JSON array in the response
            start = text.find('[')
            end = text.rfind(']')
            if start != -1 and end != -1 and end > start:
                json_text = text[start:end+1]
                try:
                    parsed = json.loads(json_text)
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and "value" in item and "type" in item:
                                value = item["value"].strip() if isinstance(item["value"], str) else str(item["value"]).strip()
                                ptype = item["type"].strip().upper() if isinstance(item["type"], str) else str(item["type"]).strip().upper()
                                # Validate type is in configured entity types
                                if value and ptype and ptype in entity_types:
                                    pii_list.append({"value": value, "type": ptype})
                except json.JSONDecodeError:
                    pass
        else:
            # Already parsed list
            if isinstance(result, list):
                for item in result:
                    if isinstance(item, dict) and "value" in item and "type" in item:
                        value = item["value"].strip() if isinstance(item["value"], str) else str(item["value"]).strip()
                        ptype = item["type"].strip().upper() if isinstance(item["type"], str) else str(item["type"]).strip().upper()
                        if value and ptype and ptype in entity_types:
                            pii_list.append({"value": value, "type": ptype})
        
        # Deduplicate by value (keep first occurrence with its type)
        seen = set()
        normalized_pii = []
        for pii in pii_list:
            value = pii["value"]
            if value not in seen:
                seen.add(value)
                normalized_pii.append(pii)
        
        logger.info(f"PII detected: {len(normalized_pii)} entities")
        for pii in normalized_pii:
            logger.debug(f"  {pii['type']}: {pii['value']}")
        
        # Deterministically assign placeholders and build mapping
        pii_map = {}
        type_counters = {}
        masked_context = context
        
        for pii in normalized_pii:
            value = pii["value"]
            ptype = pii["type"]
            
            # Increment counter for this type
            type_counters[ptype] = type_counters.get(ptype, 0) + 1
            
            # Build token using config format
            token = token_format.format(TYPE=ptype, N=type_counters[ptype])
            
            # Map token to original value
            pii_map[token] = value
            
            # Replace all occurrences of this value in context
            masked_context = masked_context.replace(value, token)
        
        return {
            **state,
            "masked_context": masked_context,
            "pii_map": pii_map,
        }


def cloud_synthesis_node(state: AgentState) -> AgentState:
    """Send masked context to cloud LLM for answer synthesis."""
    with tracer.start_as_current_span("cloud_synthesis"):
        logger.info("Synthesizing answer with cloud LLM")
        # Use cloud provider priority from config
        cloud_provider = None
        cloud_llm = None
        
        for provider in config.cloud_provider_priority:
            provider_config = config.get(f"cloud_providers.{provider}", {})
            api_key_env = provider_config.get("api_key_env")
            
            if api_key_env and os.getenv(api_key_env):
                cloud_provider = provider
                
                if provider == "gemini":
                    cloud_llm = ChatGoogleGenerativeAI(
                        model=provider_config.get("model"),
                        google_api_key=os.getenv(api_key_env),
                        temperature=provider_config.get("temperature", 0),
                    )
                elif provider in ["nvidia", "openai"]:
                    from langchain_openai import ChatOpenAI
                    cloud_llm = ChatOpenAI(
                        model=provider_config.get("model"),
                        api_key=os.getenv(api_key_env),
                        base_url=provider_config.get("base_url"),
                        temperature=provider_config.get("temperature", 0),
                    )
                break
        
        if cloud_llm is None:
            raise RuntimeError("No cloud API key found. Configure one of: " + ", ".join(
                config.get(f"cloud_providers.{p}.api_key_env") for p in config.cloud_provider_priority
            ))
        
        logger.info(f"Using cloud provider: {cloud_provider}")
        prompt = ChatPromptTemplate.from_template(CLOUD_SYNTHESIS_PROMPT)
        chain = prompt | cloud_llm
        
        result = chain.invoke({
            "question": state["question"],
            "masked_context": state["masked_context"],
        })
        
        # Handle different response types (string vs AIMessage)
        if isinstance(result, str):
            cloud_answer = result
        else:
            cloud_answer = result.content
        
        logger.info(f"Cloud answer received ({len(cloud_answer)} chars)")
        return {
            **state,
            "cloud_answer": cloud_answer,
        }


def deanonymize_node(state: AgentState) -> AgentState:
    """Deterministically restore PII tokens in the answer using Python."""
    with tracer.start_as_current_span("deanonymize"):
        logger.info("De-anonymizing answer")
        masked_answer = state["cloud_answer"]
        pii_map = state["pii_map"]
        
        # Sort tokens by length (longest first) to avoid partial replacements
        # e.g., replace [PERSON_1] before [PERSON_10]
        sorted_tokens = sorted(pii_map.keys(), key=len, reverse=True)
        
        final_answer = masked_answer
        for token in sorted_tokens:
            final_answer = final_answer.replace(token, pii_map[token])
        
        logger.info(f"Restored {len(pii_map)} PII tokens")
        # Build privacy audit info
        privacy_audit = {
            "pii_detected": list(pii_map.values()),
            "tokens_used": list(pii_map.keys()),
            "masking_model": config.local_llm_model,
            "cloud_model": config.cloud_llm_model,
            "search_queries": state.get("search_queries", []),
            "num_chunks_retrieved": len(state.get("retrieved_docs", [])),
        }
        
        return {
            **state,
            "final_answer": final_answer,
            "privacy_audit": privacy_audit,
        }


MAX_RETRIES = 1


def grade_retrieval(state: AgentState) -> str:
    """Grade if retrieved docs are sufficient to answer the question."""
    with tracer.start_as_current_span("grade_retrieval"):
        if not state.get("retrieved_docs"):
            return "rewrite_query"
        
        local_llm = OllamaLLM(model=config.local_llm_model)
        context = "\n\n".join(state["retrieved_docs"])
        
        prompt = ChatPromptTemplate.from_template(GRADE_RETRIEVAL_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({"question": state["question"], "context": context})
        answer = (result if isinstance(result, str) else result.content).strip().lower()
        
        logger.info(f"Retrieval grade: {answer}")
        
        # Circuit breaker: check retry count
        retry_count = state.get("retry_count", 0)
        if answer == "no" and retry_count < MAX_RETRIES:
            logger.info(f"Retry {retry_count + 1}/{MAX_RETRIES}: rewriting query")
            return "rewrite_query"
        elif answer == "no":
            logger.warning("Max retries reached, proceeding with available context")
            return "proceed_insufficient"
        return "proceed"


def route_query(state: AgentState) -> str:
    """Route to local-only or cloud path based on query complexity."""
    with tracer.start_as_current_span("route_query"):
        local_llm = OllamaLLM(model=config.local_llm_model)
        
        prompt = ChatPromptTemplate.from_template(ROUTE_QUERY_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({"question": state["question"]})
        decision = (result if isinstance(result, str) else result.content).strip().lower()
        
        logger.info(f"Query routing: {decision}")
        return "local" if decision == "local" else "cloud"


def should_deanonymize(state: AgentState) -> str:
    """Skip de-anonymization if no PII was found (Zero-PII Fast Path)."""
    if not state.get("pii_map"):
        logger.info("Zero-PII Fast Path: skipping de-anonymization")
        return "skip"
    return "deanonymize"


def rewrite_query_node(state: AgentState) -> AgentState:
    """Rewrite search queries for broader retrieval."""
    with tracer.start_as_current_span("rewrite_query"):
        logger.info("Rewriting query for broader search")
        local_llm = OllamaLLM(model=config.local_llm_model)
        
        prompt = ChatPromptTemplate.from_template(REWRITE_QUERY_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({
            "question": state["question"],
            "search_queries": state.get("search_queries", []),
        })
        
        import json
        try:
            text = (result if isinstance(result, str) else result.content).strip()
            start = text.find('[')
            end = text.rfind(']')
            if start != -1 and end != -1:
                new_queries = json.loads(text[start:end+1])
            else:
                new_queries = [state["question"]]
        except:
            new_queries = [state["question"]]
        
        return {
            **state,
            "search_queries": new_queries,
            "retry_count": state.get("retry_count", 0) + 1,
        }


def local_answer_node(state: AgentState) -> AgentState:
    """Answer directly with local LLM (no cloud, no PII masking overhead)."""
    with tracer.start_as_current_span("local_answer"):
        logger.info("Local-only path: answering with qwen3:14b")
        local_llm = OllamaLLM(model=config.local_llm_model)
        context = "\n\n".join(state.get("retrieved_docs", []))
        
        prompt = ChatPromptTemplate.from_template(LOCAL_ANSWER_PROMPT)
        chain = prompt | local_llm
        
        result = chain.invoke({"question": state["question"], "context": context})
        answer = result if isinstance(result, str) else result.content
        
        privacy_audit = {
            "pii_detected": [],
            "tokens_used": [],
            "masking_model": "none",
            "cloud_model": "local_only",
            "search_queries": state.get("search_queries", []),
            "num_chunks_retrieved": len(state.get("retrieved_docs", [])),
            "route": "local_only",
        }
        
        return {
            **state,
            "final_answer": answer,
            "privacy_audit": privacy_audit,
        }


def build_graph() -> StateGraph:
    """Build the LangGraph workflow with conditional edges."""
    workflow = StateGraph(AgentState)
    
    # Add nodes (only actual state-updating functions)
    workflow.add_node("expand_queries", expand_queries_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("mask_pii", mask_pii_node)
    workflow.add_node("local_answer", local_answer_node)
    workflow.add_node("cloud_synthesis", cloud_synthesis_node)
    workflow.add_node("deanonymize", deanonymize_node)
    
    # Virtual pass-through node for routing decisions
    def _pass(state: AgentState) -> AgentState:
        return state
    
    workflow.add_node("_route_after_retrieve", _pass)
    workflow.add_node("_route_after_mask", _pass)
    
    # Zero-PII Fast Path helper
    def _copy_cloud_answer(state: AgentState) -> AgentState:
        return {**state, "final_answer": state.get("cloud_answer", "")}
    workflow.add_node("_copy_cloud_answer", _copy_cloud_answer)
    
    # Add edges
    workflow.set_entry_point("expand_queries")
    workflow.add_edge("expand_queries", "retrieve")
    
    # Retrieval grader with circuit breaker - pure router function
    workflow.add_conditional_edges(
        "retrieve",
        grade_retrieval,
        {
            "rewrite_query": "rewrite_query",
            "proceed": "_route_after_retrieve",
            "proceed_insufficient": "_route_after_retrieve",
        }
    )
    workflow.add_edge("rewrite_query", "retrieve")  # loop back
    
    # Cost router: local vs cloud - pure router function
    workflow.add_conditional_edges(
        "_route_after_retrieve",
        route_query,
        {
            "local": "local_answer",
                "cloud": "mask_pii",  # Go to mask_pii first, then it flows to _route_after_mask
        }
    )
    
        # After mask_pii, go to cloud_synthesis via _route_after_mask
    workflow.add_conditional_edges(
        "_route_after_mask",
        lambda s: "cloud_synthesis",
        {
            "cloud_synthesis": "cloud_synthesis",
        }
    )
    workflow.add_edge("mask_pii", "_route_after_mask")
    
    workflow.add_edge("local_answer", END)
    
    # Zero-PII Fast Path
    workflow.add_conditional_edges(
        "cloud_synthesis",
        should_deanonymize,
        {
            "deanonymize": "deanonymize",
            "skip": "_copy_cloud_answer",
        }
    )
    workflow.add_edge("_copy_cloud_answer", END)
    workflow.add_edge("deanonymize", END)
    
    return workflow.compile()


# Compile the graph
agent_graph = build_graph()


def run_agentic_rag(question: str) -> Dict[str, Any]:
    """Run the complete Agentic RAG pipeline."""
    initial_state = AgentState(
        question=question,
        search_queries=[],
        retrieved_docs=[],
        masked_context="",
        pii_map={},
        cloud_answer="",
        final_answer="",
        privacy_audit={},
        retry_count=0,
        route_local=False,
    )
    
    result = agent_graph.invoke(initial_state)
    return {
        "answer": result["final_answer"],
        "privacy_audit": result["privacy_audit"],
    }


if __name__ == "__main__":
    import sys
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is the company's privacy policy?"
    result = run_agentic_rag(question)
    print(f"Answer: {result['answer']}")
    print(f"Privacy Audit: {result['privacy_audit']}")