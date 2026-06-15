from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import PGVector
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from urllib.parse import quote_plus

load_dotenv()

# ---------- Config -------------
password = quote_plus(os.getenv('POSTGRES_PASSWORD'))

CONNECTION_STRING = (
    f"postgresql+psycopg2://"
    f"{os.getenv('POSTGRES_USER')}:"
    f"{password}@"
    f"{os.getenv('POSTGRES_HOST')}:"
    f"{os.getenv('POSTGRES_PORT')}/"
    f"{os.getenv('POSTGRES_DB')}"
)

COLLECTION_NAME = "my_embeddings"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# singleton — model loads only once
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(model_name=MODEL_NAME)
    return _embedding_model


def store_embeddings(docs: list[Document]) -> PGVector:
    """Embed and store documents into pgvector. Run once."""
    vectorstore = PGVector.from_documents(
        documents=docs,
        embedding=get_embedding_model(),
        collection_name=COLLECTION_NAME,
        connection_string=CONNECTION_STRING,
        use_jsonb=True,
    )
    print(f"✅ Stored {len(docs)} chunks successfully!")
    return vectorstore


def load_vectorstore() -> PGVector:
    """Load existing vectorstore — no re-embedding."""
    return PGVector(
        collection_name=COLLECTION_NAME,
        connection_string=CONNECTION_STRING,
        embedding_function=get_embedding_model(),
        use_jsonb=True,
    )