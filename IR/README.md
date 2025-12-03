# Local Information Retrieval System (TF-IDF + BM25)

## Requirements
pip install scikit-learn
pip install rank-bm25
pip install nltk

## How to Run
1. Place all text documents inside `Articles.csv/`
2. Run the system:
   python main.py

## Featuresss
- TF-IDF indexing and retrieval
- BM25 indexing and retrieval
- Preprocessing: lowercase, regex-cleaning, stopword removal, stemming
- Evaluation: Precision@K + response time
