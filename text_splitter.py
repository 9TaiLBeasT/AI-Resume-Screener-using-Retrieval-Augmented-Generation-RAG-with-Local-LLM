from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents, chunk_size=1500, chunk_overlap=300):
    """
    Splits a list of Langchain Document objects into smaller chunks.
    
    Args:
        documents (list): List of Langchain Document objects.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The overlap between consecutive chunks.
        
    Returns:
        list: A list of split Langchain Document objects.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    from resume_loader import load_resumes
    docs = load_resumes()
    if docs:
        chunks = split_documents(docs)
        print(f"Split {len(docs)} documents into {len(chunks)} chunks.")
    else:
        print("No resumes found to split.")
