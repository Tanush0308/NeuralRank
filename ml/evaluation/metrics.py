import numpy as np

def mrr_at_k(results: list, qrels: dict, k: int = 10) -> float:
    """
    Calculates Mean Reciprocal Rank at K.
    results: list of lists, where each inner list contains retrieved doc_ids for a query
    qrels: dict mapping query_id to a set of relevant doc_ids
    """
    mrr = 0.0
    for query_id, retrieved_docs in results:
        relevant_docs = qrels.get(query_id, set())
        for rank, doc_id in enumerate(retrieved_docs[:k]):
            if doc_id in relevant_docs:
                mrr += 1.0 / (rank + 1)
                break
    return mrr / len(results) if results else 0.0

def ndcg_at_k(results: list, qrels: dict, k: int = 10) -> float:
    """
    Calculates Normalized Discounted Cumulative Gain at K.
    Assuming binary relevance (1 if in qrels, else 0).
    """
    ndcg = 0.0
    for query_id, retrieved_docs in results:
        relevant_docs = qrels.get(query_id, set())
        dcg = 0.0
        idcg = 0.0
        
        # Calculate DCG
        for rank, doc_id in enumerate(retrieved_docs[:k]):
            if doc_id in relevant_docs:
                dcg += 1.0 / np.log2(rank + 2)
                
        # Calculate IDCG
        for rank in range(min(k, len(relevant_docs))):
            idcg += 1.0 / np.log2(rank + 2)
            
        if idcg > 0:
            ndcg += dcg / idcg
            
    return ndcg / len(results) if results else 0.0

def recall_at_k(results: list, qrels: dict, k: int = 10) -> float:
    """
    Calculates Recall at K.
    """
    recall = 0.0
    for query_id, retrieved_docs in results:
        relevant_docs = qrels.get(query_id, set())
        if not relevant_docs:
            continue
        
        retrieved_relevant = sum(1 for doc_id in retrieved_docs[:k] if doc_id in relevant_docs)
        recall += retrieved_relevant / len(relevant_docs)
        
    return recall / len(results) if results else 0.0
