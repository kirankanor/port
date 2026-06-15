import pandas as pd
import numpy as np
from retrieval.retriever import retrieve
from llm.chain import build_chain
from embeddings.hf import get_embedding_model
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import time

load_dotenv()

# ============================================================
# METRICS
# ============================================================

def compute_context_precision(question: str, docs: list) -> float:
    """
    How many retrieved chunks are actually relevant to the question.
    High precision = retriever pulls useful chunks, less noise.
    """
    if not docs:
        return 0.0

    stopwords = {"the", "a", "an", "is", "are", "was", "were",
                 "what", "how", "why", "when", "who", "which",
                 "in", "of", "to", "and", "or", "for", "on", "at"}

    q_tokens = set(question.lower().split()) - stopwords
    relevant = 0

    for doc in docs:
        doc_tokens = set(doc.page_content.lower().split())
        overlap = q_tokens & doc_tokens
        if len(overlap) / max(len(q_tokens), 1) > 0.2:
            relevant += 1

    return round(relevant / len(docs), 3)


def compute_context_recall(ground_truth: str, docs: list) -> float:
    """
    How much of the ground truth information exists in retrieved chunks.
    High recall = retriever didn't miss important chunks.
    """
    if not docs:
        return 0.0

    gt_tokens = set(ground_truth.lower().split())
    context_tokens = set()

    for doc in docs:
        context_tokens.update(doc.page_content.lower().split())

    overlap = gt_tokens & context_tokens
    return round(len(overlap) / max(len(gt_tokens), 1), 3)


def compute_answer_relevance(question: str, predicted: str, model) -> float:
    """
    How directly the answer addresses the question.
    Uses embeddings — captures semantic meaning not just word overlap.
    High score = answer is on topic.
    """
    q_vec = np.array(model.embed_query(question)).reshape(1, -1)
    a_vec = np.array(model.embed_query(predicted)).reshape(1, -1)
    score = cosine_similarity(q_vec, a_vec)[0][0]
    return round(float(score), 3)


def compute_faithfulness(predicted: str, docs: list) -> float:
    """
    Whether the answer is supported by retrieved context.
    Splits answer into sentences, checks each against context.
    Low score = model is hallucinating or using its own memory.
    """
    if not docs:
        return 0.0

    context_tokens = set()
    for doc in docs:
        context_tokens.update(doc.page_content.lower().split())

    sentences = [s.strip() for s in predicted.split(".") if len(s.strip()) > 10]
    if not sentences:
        return 0.0

    faithful = 0
    for sentence in sentences:
        sent_tokens = set(sentence.lower().split())
        overlap = sent_tokens & context_tokens
        if len(overlap) / max(len(sent_tokens), 1) > 0.4:
            faithful += 1

    return round(faithful / len(sentences), 3)


def compute_semantic_similarity(predicted: str, ground_truth: str, model) -> float:
    """
    Semantic similarity between predicted and ground truth answer.
    Replaces BLEU/ROUGE/F1 — captures meaning not just word matching.
    High score = model gave correct answer even if worded differently.
    """
    pred_vec = np.array(model.embed_query(predicted)).reshape(1, -1)
    gt_vec = np.array(model.embed_query(ground_truth)).reshape(1, -1)
    score = cosine_similarity(pred_vec, gt_vec)[0][0]
    return round(float(score), 3)


def unanswerable_handled(predicted: str) -> bool:
    """
    Did the model correctly admit it doesn't know?
    Important for your 3 unanswerable questions.
    """
    phrases = ["don't know", "do not know", "not in the context",
               "cannot answer", "no information", "not provided",
               "not mentioned", "cannot find"]
    return any(p in predicted.lower() for p in phrases)


# ============================================================
# MAIN EVALUATION
# ============================================================

def evaluate():
    df = pd.read_csv("data/rag_testset.csv")
    chain = build_chain()
    embedding_model = get_embedding_model()

    results = []

    for _, row in df.iterrows():
        print(f"\nEvaluating {row['id']} | {row['type']} | {row['difficulty']}")
        print(f"Q: {row['question'][:80]}...")

        question = row["question"]
        ground_truth = row["ground_truth_answer"]
        is_unanswerable = row["unanswerable"]

        predicted = chain.invoke(question)
        docs = retrieve(question)

        # compute metrics
        ctx_precision   = compute_context_precision(question, docs)
        ctx_recall      = compute_context_recall(ground_truth, docs)
        ans_relevance   = compute_answer_relevance(question, predicted, embedding_model)
        faithfulness    = compute_faithfulness(predicted, docs)
        semantic_sim    = compute_semantic_similarity(predicted, ground_truth, embedding_model)
        unanswerable_ok = unanswerable_handled(predicted) if is_unanswerable else None

        results.append({
            "id":                   row["id"],
            "type":                 row["type"],
            "difficulty":           row["difficulty"],
            "question":             question,
            "ground_truth":         ground_truth,
            "predicted":            predicted,
            "context_precision":    ctx_precision,
            "context_recall":       ctx_recall,
            "answer_relevance":     ans_relevance,
            "faithfulness":         faithfulness,
            "semantic_similarity":  semantic_sim,
            "unanswerable_handled": unanswerable_ok,
        })

        print(f"Ctx Precision: {ctx_precision} | Ctx Recall: {ctx_recall}")
        print(f"Ans Relevance: {ans_relevance} | Faithfulness: {faithfulness}")
        print(f"Semantic Similarity: {semantic_sim}")

        time.sleep(1)

    results_df = pd.DataFrame(results)
    results_df.to_csv("evaluations/results.csv", index=False)

    # ============================================================
    # SUMMARY
    # ============================================================
    metric_cols = ["context_precision", "context_recall",
                   "answer_relevance", "faithfulness", "semantic_similarity"]

    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)

    print("\n--- Overall Averages ---")
    for col in metric_cols:
        print(f"{col:<25} {results_df[col].mean():.3f}")

    unanswerable_df = results_df[results_df["unanswerable_handled"].notna()]
    if len(unanswerable_df) > 0:
        rate = unanswerable_df["unanswerable_handled"].mean()
        print(f"\nUnanswerable handled:     {rate:.1%} ({int(rate * len(unanswerable_df))}/{len(unanswerable_df)})")

    print("\n--- By Question Type ---")
    print(results_df.groupby("type")[metric_cols].mean().round(3).to_string())

    print("\n--- By Difficulty ---")
    print(results_df.groupby("difficulty")[metric_cols].mean().round(3).to_string())

    print("\n✅ Full results saved to evaluation/results.csv")


if __name__ == "__main__":
    evaluate()