import re
from collections import defaultdict
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser
from prompts import get_master_prompt
from vector_store import retrieve_per_source, load_vector_store

LLM_MODEL = "gemini-3-flash-preview:latest"  # User's chosen local model

def get_llm():
    return OllamaLLM(model=LLM_MODEL)

def strip_thinking(text):
    """Removes <think>...</think> blocks from model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def source_to_name(source):
    """Converts a filename to a short readable candidate name."""
    name = source.replace("\\", "/").split("/")[-1]
    name = re.sub(r"\.(pdf|PDF)$", "", name)
    name = re.sub(r"[_\-\[\]()]+", " ", name)
    name = re.sub(r"\s{2,}", " ", name)
    return name.strip()

def create_rag_chain():
    """Validates vector store exists. Returns chain or None."""
    if not load_vector_store():
        return None
    llm = get_llm()
    chain = get_master_prompt() | llm | StrOutputParser()
    return chain

def ask_question(query, chain=None, progress_callback=None, chat_history=""):
    """
    RAG Pipeline with Single-Pass Pattern (Optimized for Speed):
    1. Retrieve chunks per source
    2. Format all chunks into a single combined context block
    3. Make 1 single LLM call to answer the user's HR query with Memory
    """
    if chain is None:
        chain = create_rag_chain()

    if not chain:
        return "System not initialized. Please upload and index resumes first.", []

    # Step 1: Retrieve per-source. Only taking 1 chunk to keep context extremely small and fast.
    all_docs = retrieve_per_source(query, chunks_per_source=1)
    if not all_docs:
        return "No resumes indexed yet. Please upload and process resumes first.", []

    # Step 2: Group docs by source and format nicely
    grouped = defaultdict(list)
    for doc in all_docs:
        grouped[doc.metadata.get("source", "Unknown")].append(doc)

    n = len(grouped)
    if progress_callback:
        progress_callback(n)

    print(f"  Formatting {len(all_docs)} retrieved chunks for {n} candidates...")
    
    extracted_profiles = []
    for source, docs in grouped.items():
        name = source_to_name(source)
        doc_texts = "\n\n".join(doc.page_content for doc in docs)
        block = f"======== Candidate: {name} ========\n{doc_texts}\n====================================="
        extracted_profiles.append(block)

    combined_context = "\n\n".join(extracted_profiles)

    # Step 3: Single LLM Call with Chat History
    print("  Generating analysis using Single-Pass LLM call (Fast Mode with Memory)...")
    try:
        final_answer = chain.invoke({
            "context": combined_context,
            "question": query,
            "chat_history": chat_history
        })
        return strip_thinking(final_answer), all_docs
    except Exception as e:
        return f"Error during final analysis: {e}", all_docs
