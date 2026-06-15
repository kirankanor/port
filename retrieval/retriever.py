from embeddings.hf import load_vectorstore

def retrieve(query: str, k: int = 4) -> list:
    """Retrieve top k similar chunks from pgvector."""
    vs = load_vectorstore()
    return vs.similarity_search(query=query, k=k)