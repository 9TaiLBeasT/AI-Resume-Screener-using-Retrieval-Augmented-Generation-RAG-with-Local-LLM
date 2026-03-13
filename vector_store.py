import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

VECTOR_INDEX_DIR = "vector_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    """Initializes and returns the HuggingFace embeddings model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def create_vector_store(chunks):
    """
    Creates a FAISS vector store from text chunks and saves it locally.
    """
    if not chunks:
        print("No chunks provided to create vector store.")
        return None

    embeddings = get_embeddings()
    print("Creating FAISS vector store...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    os.makedirs(VECTOR_INDEX_DIR, exist_ok=True)
    vector_store.save_local(VECTOR_INDEX_DIR)
    print(f"Vector store saved to {VECTOR_INDEX_DIR}")
    return vector_store

def load_vector_store():
    """
    Loads the FAISS vector store from the local directory.
    """
    if os.path.exists(VECTOR_INDEX_DIR) and os.listdir(VECTOR_INDEX_DIR):
        embeddings = get_embeddings()
        vector_store = FAISS.load_local(
            VECTOR_INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
        return vector_store
    return None

def get_all_sources(vector_store):
    """Returns a list of all unique source filenames in the vector store."""
    sources = set()
    for doc_id in vector_store.docstore._dict:
        doc = vector_store.docstore._dict[doc_id]
        src = doc.metadata.get("source", "")
        if src:
            sources.add(src)
    return list(sources)

def retrieve_per_source(query, chunks_per_source=3):
    """
    Retrieves the top-N most relevant chunks PER SOURCE (resume file).
    This guarantees every indexed resume is represented in the context,
    regardless of overall similarity scores.

    Returns:
        list: Combined list of Document chunks from all sources.
    """
    vector_store = load_vector_store()
    if not vector_store:
        return []

    sources = get_all_sources(vector_store)
    print(f"  Found {len(sources)} source(s) in index: {sources}")

    all_chunks = []
    for source in sources:
        # Filter results to only this source file
        results = vector_store.similarity_search(
            query,
            k=chunks_per_source,
            filter={"source": source}
        )
        print(f"  Retrieved {len(results)} chunk(s) from: {source}")
        all_chunks.extend(results)

    return all_chunks

def get_retriever():
    """Returns the vector store retriever (used as fallback)."""
    vector_store = load_vector_store()
    if vector_store:
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 6, "fetch_k": 20}
        )
    return None
