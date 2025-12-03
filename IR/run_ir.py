# run_ir.py
from indexer import Indexer
from retrieval import RetrievalEngine
from evaluate import evaluate_query

def main():  # Added def
    dataset_path = "Articles.csv/" 
    
    indexer = Indexer(dataset_path)
    
    indexer.build_indexes()
    engine = RetrievalEngine(indexer)
    print("\nSimple local IR system (TF-IDF + BM25). Type 'exit' to quit.")  
    
    while True:
        query = input("\nEnter your search query (or 'exit'): ").strip()  
        if query.lower() == "exit":
            print("Exiting.")
            break
        
        if not query:
            print("Please enter a non-empty query.")
            continue
        
        print("\n--- TF-IDF Results ---") 
        
        for doc, score in engine.tfidf_search(query, 5):
            print(f"{doc} | Score: {score:.6f}")
        
        print("\n--- BM25 Results ---") 
        for doc, score in engine.bm25_search(query, 5):
            print(f"{doc} | Score: {score:.6f}")
        
        
        relevant = []
        if False: 
            metrics = evaluate_query(engine, query, relevant)
            print("\nEvaluation:", metrics)  
        else:
            print("\nEvaluation skipped (no relevant docs provided).")  

if __name__ == "__main__":
    main() 