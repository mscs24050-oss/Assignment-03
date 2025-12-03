from preprocess import preprocess
import numpy as np

class RetrievalEngine:
    def __init__(self, indexer):
        self.indexer = indexer
    
    def tfidf_search(self, query, top_k=5):
        query_tok = " ".join(preprocess(query))
        query_vec = self.indexer.tfidf_vectorizer.transform([query_tok])
        scores = (query_vec @ self.indexer.tfidf_matrix.T).toarray()[0]
        
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.indexer.doc_ids[i], scores[i]) for i in top_idx]
    
    def bm25_search(self, query, top_k=5):
        query_tok = preprocess(query)
        scores = self.indexer.bm25.get_scores(query_tok)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.indexer.doc_ids[i], scores[i]) for i in top_idx]