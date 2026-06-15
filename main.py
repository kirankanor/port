from llm.chain import build_chain
from dotenv import load_dotenv
import os

load_dotenv()

# verify api key is loaded
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env file")

if __name__ == "__main__":
    print("Building chain...")
    chain = build_chain()
    print("Ready!\n")

    while True:
        q = input("Ask a question (q to quit): ")
        if q.lower() == "q":
            break
        answer = chain.invoke(q)
        print(f"\nAnswer: {answer}\n")