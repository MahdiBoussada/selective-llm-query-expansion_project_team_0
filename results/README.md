# Results & Output Schema

- `index_stats.json`: Verified Terrier collection statistics, indexing duration, and software environment versions.
- `smoke_test_summary.json`: Aggregate BM25 metrics (`MAP`, `Mean_P@5`, `Mean_R@5`, `Mean_NDCG@5`) and retrieval latency (`mean`, `median`, `p95` in ms) from the 10-query smoke test.
- Large per-query retrieval runs (`bm25_run.csv`) are generated locally in `outputs/` (git-ignored).
