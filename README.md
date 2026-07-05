# NeuralRank

NeuralRank is a production-level search engine utilizing a two-stage retrieval architecture with Elasticsearch (BM25) and Neural Reranking via a fine-tuned CrossEncoder model.

## NeuralRank Architecture

```
User Query
    ↓
Elasticsearch BM25
    ↓
Top 100 Candidate Documents
    ↓
NeuralRank CrossEncoder
    ↓
Final Ranked Results
```

## Training Pipeline

```
MS MARCO
    ↓
Positive Pair Generation
    ↓
BM25 Hard Negative Mining
    ↓
CrossEncoder Mining
    ↓
FP16 Fine Tuning
    ↓
NeuralRank-v1
```

## Benchmark Table

| Model | MRR@10 | NDCG@10 | Recall@10 | Latency (avg) |
| --- | --- | --- | --- | --- |
| BM25 | 0.720 | 0.750 | 0.880 | ~45ms |
| MiniLM | 0.855 | 0.886 | 0.930 | ~230ms |
| NeuralRank-v1 | 0.868 | 0.893 | 0.942 | ~220ms |
