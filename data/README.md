# Dataset Acquisition Instructions

Do **not** commit the LongEval corpus or qrels to Git.

1. Download the official LongEval 2024 French Web Retrieval training collection from:
   https://clef-longeval.github.io/2024/data/
2. Extract it locally outside this repository (or inside `data/`, which is git-ignored).
3. Verified relative paths inside the extracted archive:
   - French TREC documents (127 files): `LongEval Train Collection/2023_01/French/Documents/Trec/collector_kodicare_*.txt`
   - Official French queries: `LongEval Train Collection/2023_01/French/Queries/train.trec`
   - Official French qrels: `LongEval Train Collection/2023_01/French/Qrels/train.txt`
4. Use `query_allocation.csv` (or `query_allocation.json`) in this folder to select your team's disjoint query IDs.
