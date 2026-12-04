# Selective LLM-Based Query Expansion for French IR — Shared Infrastructure (Team 0)

**Infrastructure Maintainers:** Brahim Mehdi Boussada / Yanis Tarsalt / Brahim Boukthir (Team 0)  
**Official Dataset Page:** https://clef-longeval.github.io/2024/data/

This repository contains the shared indexing script, unified BM25 evaluation script, disjoint team query allocation, and validation documentation for the French LongEval corpus. **Teams 1–5 must load the distributed `longeval_french_index/` archive in read-only mode and must not rebuild or modify it.**

---

## 1. Verified Dataset Paths

Download and extract the official CLEF LongEval training collection from the link above. Inside the extracted archive, the verified French collection paths are:

- **TREC Documents (127 files):** `LongEval Train Collection/2023_01/French/Documents/Trec/collector_kodicare_*.txt`
- **Official Queries:** `LongEval Train Collection/2023_01/French/Queries/train.trec` (and `train.tsv`)
- **Official Relevance Judgments (qrels):** `LongEval Train Collection/2023_01/French/Qrels/train.txt`

Raw documents, qrels, and the generated Terrier index are excluded from version control via `.gitignore`.

---

## 2. Software & Hardware Environment

| Component | Version / Specification |
| :--- | :--- |
| Operating System | Ubuntu Linux on WSL 2 |
| Index Build Hardware | AMD Ryzen 7 6800H, 16 GB RAM (7 GB JVM heap for indexing, 4 GB for retrieval) |
| Python | 3.14 |
| Java | OpenJDK 17 (`openjdk-17-jdk`) |
| Terrier | 5.11 (`terrier-python-helper 0.0.8`) |
| Python Dependencies | Pinned in `requirements.txt` (`python-terrier`, `nltk`, `pandas`, `numpy`, `ir-measures`, `pyyaml`) |

---

## 3. French Preprocessing & Indexing Configuration

The same French term-processing pipeline is applied consistently during indexing and retrieval:

- **Indexer:** `pt.TRECCollectionIndexer` with `IndexingType.SINGLEPASS`, `blocks=False`, `meta={"docno": 32}`
- **Skipped TREC Tags:** `DOCHDR,DOCID` (prevents indexing repeated document IDs as vocabulary terms)
- **Tokeniser:** Terrier `UTFTokeniser` (preserves French accented characters; explicitly enforced in both `build_index.py` and `eval.py`)
- **Stopword Removal:** 157 French stopwords from NLTK (`stopwords.words("french")`), persisted in `data.properties` via `PyTerrierCustomStopwordList$Retrieval`
- **Stemming:** Terrier `FrenchSnowballStemmer`
- **Retrieval Model:** BM25 (`bm25.k_1 = 1.2`, `bm25.b = 0.75`, `num_results = 1000`)

---

## 4. Shared Index Statistics

| Statistic | Value |
| :--- | :---: |
| Indexed Documents (N) | 2,049,729 |
| Empty Documents Logged | 76 |
| Vocabulary Size (V, unique terms) | 5,278,422 |
| Total Indexed Tokens (T) | 1,250,575,264 |
| Total Postings Pointers | 612,757,679 |
| Average Document Length (T/N) | 610.12 |
| Indexing Duration | 28m 12s (1,692 s) |
| Uncompressed Index Size | 1.6 GB |

---

## 5. Team Query Allocation

Eligible official query IDs (queries with at least one relevant document in `Qrels/train.txt`) are partitioned into five disjoint, evenly sized blocks for **Team 1** through **Team 5** in:

- `data/query_allocation.csv`
- `data/query_allocation.json`

Teams must run experiments exclusively on their assigned query IDs without modifying query text or relevance judgments.

---

## 6. Instructions for Teams 1–5 (Read-Only Usage)

### Step 1 — Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Extract the Shared Index Locally

Download `longeval_french_index.tar.gz` from the shared Drive link and extract it onto **local SSD storage** (on Google Colab, extract into `/content/`, never directly inside `/content/drive/`):

```bash
tar -xzf longeval_french_index.tar.gz -C /path/to/local_workspace/
```

### Step 3 — Run Shared Baseline BM25 Evaluation

Replace `Team_1` and the local paths below with your team ID and local directories:

```bash
python eval.py \
  --index_dir "/path/to/local_workspace/longeval_french_index" \
  --queries "/path/to/LongEval Train Collection/2023_01/French/Queries/train.trec" \
  --qrels "/path/to/LongEval Train Collection/2023_01/French/Qrels/train.txt" \
  --qids_csv "./data/query_allocation.csv" \
  --team "Team_1" \
  --out_dir "./outputs/team1_baseline"
```

### Step 4 — Reuse the Retriever in Expansion Pipelines

```python
from eval import init_pyterrier, load_bm25_retriever, sanitize_french_query, evaluate_run

init_pyterrier(mem_mb=4000)
_, bm25 = load_bm25_retriever("/path/to/local_workspace/longeval_french_index")
```

---

## 7. Smoke-Test Summary

Validated on 10 eligible official queries (`eval.py`, 3 warm-up runs, `time.perf_counter()`):

- **MAP:** `0.2115` | **Mean P@5:** `0.1400` | **Mean R@5:** `0.1167` | **Mean NDCG@5:** `0.1276`
- **Retrieval Latency:** `25.63 ms` mean | `24.01 ms` median | `40.73 ms` P95

See [`smoke_test.md`](smoke_test.md) for the full validation checklist.
