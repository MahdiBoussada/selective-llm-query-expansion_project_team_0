# Team Contributions — Team 0 (Retrieval Infrastructure)

## Brahim Mehdi Boussada
- Inspected and verified the official CLEF LongEval 2024 French training corpus (`2,049,729` documents across `127` TREC files), official queries (`train.trec`), and qrels (`train.txt`).
- Implemented `scripts/build_index.py` with consistent French preprocessing (`UTFTokeniser`, 157 NLTK French stopwords, `FrenchSnowballStemmer`, `SINGLEPASS` indexing) and built the shared `longeval_french_index/` (distributed read-only).
- Validated query eligibility against official qrels and generated the disjoint 5-team allocation (`data/query_allocation.csv`, `data/query_allocation.json`).
- Implemented the shared BM25 retrieval, latency timing, and evaluation script (`eval.py`).
- Executed and documented the 10-query pipeline validation (`smoke_test.md`), repository configuration (`configs/bm25.yaml`), unit tests (`tests/test_eval.py`), and usage documentation (`README.md`).
