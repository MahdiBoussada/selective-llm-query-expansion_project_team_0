# Smoke Test Report — LongEval French Shared Terrier Index

**Maintainer:** Brahim Mehdi Boussada (Team 0 — Infrastructure)  
**Date:** December 1, 2026

## 1. Validation Checklist

- **Expected document count verified:** `2,049,729` French web pages indexed across `127` TREC files (matching the official LongEval 2024 training corpus; `76` empty documents logged by Terrier).
- **Vocabulary & postings verified:** `5,278,422` unique terms, `1,250,575,264` total tokens, `612,757,679` postings pointers, and an average document length of `610.12` tokens.
- **Query IDs read cleanly:** `10` official eligible queries loaded from `train.trec` and filtered via `query_allocation.csv` (`0` excluded).
- **Exact `docno` matching with qrels:** External `<DOCNO>` identifiers (`doc0123...`, `meta={"docno": 32}`) preserved without truncation and matched directly against official relevance judgments in `Qrels/train.txt`, producing non-zero relevance scores across all metrics.
- **Consistent French preprocessing applied:** `UTFTokeniser`, `157` NLTK French stopwords (`PyTerrierCustomStopwordList$Retrieval`), and `FrenchSnowballStemmer` verified in `longeval_french_index/data.properties` and enforced at query time inside `eval.py`.

```properties
num.Documents=2049729
termpipelines=org.terrier.python.PyTerrierCustomStopwordList$Retrieval,FrenchSnowballStemmer
```

## 2. Command Executed

```bash
python ~/ir_project/eval.py \
  --index_dir "/home/mahdi_boussada/ir_project/longeval_french_index" \
  --queries "/home/mahdi_boussada/ir_project/data/LongEval Train Collection/2023_01/French/Queries/train.trec" \
  --qrels "/home/mahdi_boussada/ir_project/data/LongEval Train Collection/2023_01/French/Qrels/train.txt" \
  --qids_csv "/home/mahdi_boussada/ir_project/query_allocation.csv" \
  --limit 10 \
  --out_dir "/home/mahdi_boussada/ir_project/outputs/smoke_test"
```

## 3. Aggregate BM25 Smoke-Test Results (`k1 = 1.2`, `b = 0.75`, 10 Queries)

Retrieval latency was measured with `time.perf_counter()` after `3` warm-up runs on the local WSL 2 environment (4 GB JVM heap).

| Metric | Value |
| :--- | :---: |
| Queries Evaluated | 10 |
| Excluded Queries | 0 |
| MAP | 0.2115 |
| Mean P@5 | 0.1400 |
| Mean R@5 | 0.1167 |
| Mean NDCG@5 | 0.1276 |
| Mean Retrieval Latency (ms/query) | 25.63 |
| Median Retrieval Latency (ms/query) | 24.01 |
| P95 Retrieval Latency (ms/query) | 40.73 |

Per-query scores and ranked retrieval outputs from this test are stored locally in `outputs/smoke_test/per_query_metrics.csv` and `outputs/smoke_test/bm25_run.csv`.