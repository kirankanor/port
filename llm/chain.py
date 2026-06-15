from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from retrieval.retriever import retrieve
from dotenv import load_dotenv

load_dotenv()

RAG_PROMPT = ChatPromptTemplate.from_template("""
Use the following context to answer the question.
If the answer isn't in the context, say you don't know.

Context: {context}

Question: {question}
                                              
Answer the question and at the end always mention:
Sources: list the row numbers and source file from the context metadata.
""")

def format_docs(docs):
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        row = doc.metadata.get("row", "unknown")
        formatted.append(
            f"Source: {source} | Row: {row}\n{doc.page_content}"
        )
    return "\n\n".join(formatted)

def build_chain():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    return (
        {
            "context": lambda q: format_docs(retrieve(q)),
            "question": RunnablePassthrough()
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )