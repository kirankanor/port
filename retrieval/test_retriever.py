from retrieval.retriever import retrieve

query = "What is intellectual property in the context of AI?"
results = retrieve(query)

for i, doc in enumerate(results, start=1):
    print(f"\n{'='*50}")
    print(f"RESULT {i}")
    print(f"{'='*50}")
    print(doc.page_content)
    print(f"Metadata: {doc.metadata}")