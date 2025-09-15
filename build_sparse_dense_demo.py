from datasets import load_dataset
from langchain.docstore.document import Document
from langchain.retrievers import BM25Retriever
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
import numpy as np

# Step 1: Load a dataset
corpus = load_dataset("irds/beir_scifact", split = "docs")
queries = load_dataset("irds/beir_scifact", split = "queries")
qrels = load_dataset("irds/beir_scifact", split = "qrels")

# Build documents
docs = [Document(page_content = doc['text'], metadata = {"doc_id": doc['doc_id']}) for doc in corpus]

# Step 2: BM25 Retriever
bm25_retriever = BM25Retriever.from_documents(docs)

# Step 3: Dense Retriever (MiniLM + FAISS)
embedding_model = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embedding_model)
dense_retriever = vectorstore.as_retriever(search_kwargs = {"k": 10})

# Step 4: Evaluation Helpers
def recall_at_k(results, qrels, k = 10):
    scores = []
    for qid, retrieved in results.items():
        relevant = set(qrels[qid]) if qid in qrels else set()
        hit = any(doc in relevant for doc in retrieved[:k])
        scores.append(1.0 if hit else 0.0)
    return np.mean(scores)

def mrr(results, qrels):
    scores = []
    for qid, retrieved in results.items():
        relevant = set(qrels[qid]) if qid in qrels else set()
        rank = None
        for i, doc in enumerate(retrieved):
            if doc in relevant:
                rank = i + 1
                break
        scores.append(1.0 / rank if rank else 0.0)
    return np.mean(scores)

# Step 5: Run Retrieval
bm25_results = {}
dense_results = {}

for q in queries:
    qid = q['query_id']
    qtext = q['text']
    bm25_hits = bm25_retriever.get_relevant_documents(qtext)
    bm25_results[qid] = [d.metadata['doc_id'] for d in bm25_hits]
    dense_hits = dense_retriever.get_relevant_documents(qtext)
    dense_results[qid] = [d.metadata['doc_id'] for d in dense_hits]

# Step 6: Evaluate
print("BM25 Recall@10:", recall_at_k(bm25_results, qrels, 10))
print("BM25 MRR:", mrr(bm25_results, qrels))

print("Dense Recall@10:", recall_at_k(dense_results, qrels, 10))
print("Dense MRR:", mrr(dense_results, qrels))
