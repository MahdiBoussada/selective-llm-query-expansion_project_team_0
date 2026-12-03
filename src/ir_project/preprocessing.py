import glob
import os
import re
from typing import Dict, Iterator, List, Set, Tuple

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.snowball import FrenchStemmer

nltk.download("stopwords", quiet=True)

# Documented French stopword list: NLTK French (157) + single-letter elisions (l', d', c', etc.)
FRENCH_ELISIONS = {"l", "d", "j", "m", "n", "s", "t", "c", "qu", "jusqu", "lorsqu", "puisqu", "quoiqu"}
FRENCH_STOPWORDS: Set[str] = set(stopwords.words("french")) | FRENCH_ELISIONS
FRENCH_STEMMER = FrenchStemmer()

# Matches lowercase French alphabetic words (preserving accents, ligatures oe/ae)
FRENCH_WORD_RE = re.compile(r"[a-zàâäæçéèêëîïôœùûüÿ]+", re.UNICODE)
TERRIER_CLEAN_RE = re.compile(r"[^\w\s]", re.UNICODE)


def iter_trec_documents(trec_files: List[str]) -> Iterator[Tuple[str, str]]:
    """Streams (docno, text) pairs from LongEval TREC files with minimal RAM usage."""
    for fpath in trec_files:
        docno = None
        in_text = False
        buf: List[str] = []
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s.startswith("<DOCNO>"):
                    docno = s.replace("<DOCNO>", "").replace("</DOCNO>", "").strip()
                elif s == "<TEXT>":
                    in_text = True
                    buf = []
                elif s == "</TEXT>":
                    in_text = False
                elif s == "</DOC>":
                    if docno is not None:
                        yield docno, " ".join(buf)
                    docno = None
                    buf = []
                    in_text = False
                elif in_text:
                    buf.append(s)


def validate_collection(french_root: str) -> Dict[str, object]:
    """
    Verifies the extracted LongEval French collection structure, file counts,
    queries file, and qrels file before exploration or indexing.
    """
    trec_dir = os.path.join(french_root, "Documents", "Trec")
    queries_trec = os.path.join(french_root, "Queries", "train.trec")
    queries_tsv = os.path.join(french_root, "Queries", "train.tsv")
    qrels_file = os.path.join(french_root, "Qrels", "train.txt")

    trec_files = sorted(glob.glob(os.path.join(trec_dir, "*.txt")))
    report = {
        "french_root_exists": os.path.isdir(french_root),
        "trec_file_count": len(trec_files),
        "queries_trec_exists": os.path.isfile(queries_trec),
        "queries_tsv_exists": os.path.isfile(queries_tsv),
        "qrels_exists": os.path.isfile(qrels_file),
        "trec_files": trec_files,
        "queries_file": queries_trec,
        "qrels_file": qrels_file,
    }
    if report["trec_file_count"] == 0:
        raise FileNotFoundError(f"No TREC files found in {trec_dir}")
    if not report["queries_trec_exists"] or not report["qrels_exists"]:
        raise FileNotFoundError(f"Missing queries or qrels under {french_root}")
    return report


def normalize_text(
    text: str,
    remove_stopwords: bool = True,
    apply_stemming: bool = False,
    min_len: int = 2,
) -> List[str]:
    """
    Documented French text preprocessing pipeline (Section 4.2):
    1. Lowercase normalization
    2. French alphabetic tokenization (strips punctuation & digits, preserves accents)
    3. Optional French stopword removal (NLTK + elisions)
    4. Optional French Snowball stemming
    """
    if not isinstance(text, str) or not text:
        return []
    tokens = FRENCH_WORD_RE.findall(text.lower())
    if min_len > 1:
        tokens = [t for t in tokens if len(t) >= min_len]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in FRENCH_STOPWORDS]
    if apply_stemming:
        tokens = [FRENCH_STEMMER.stem(t) for t in tokens]
    return tokens


def preprocess_query(query: str, for_terrier: bool = True) -> str:
    """
    Applies the documented French normalization pipeline to queries.
    - for_terrier=True: strips TerrierQL-breaking punctuation while keeping French
      Unicode letters/digits so Terrier's own UTFTokeniser + FrenchStopwords +
      FrenchSnowballStemmer handles indexing/querying identically.
    - for_terrier=False: applies full Python NLTK stopword removal + FrenchSnowballStemmer.
    """
    if not isinstance(query, str):
        return ""
    if for_terrier:
        cleaned = TERRIER_CLEAN_RE.sub(" ", query).replace("_", " ")
        return re.sub(r"\s+", " ", cleaned).strip().lower()
    return " ".join(normalize_text(query, remove_stopwords=True, apply_stemming=True))


def load_queries(queries_path: str) -> pd.DataFrame:
    with open(queries_path, "r", encoding="utf-8") as f:
        content = f.read()
    nums = re.findall(r"<num>\s*(.*?)\s*</num>", content, flags=re.DOTALL)
    titles = re.findall(r"<title>\s*(.*?)\s*</title>", content, flags=re.DOTALL)
    df = pd.DataFrame({"qid": [n.strip() for n in nums], "raw_query": [t.strip() for t in titles]})
    df["query"] = df["raw_query"].apply(lambda q: preprocess_query(q, for_terrier=True))
    return df


def load_qrels(qrels_path: str) -> pd.DataFrame:
    df = pd.read_csv(
        qrels_path,
        sep=r"\s+",
        header=None,
        names=["qid", "iter", "docno", "label"],
        dtype={"qid": str, "iter": str, "docno": str, "label": int},
    )
    return df[["qid", "docno", "label"]]


def check_docno_qrels_consistency(
    qrels_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    matched_qrels_docnos: Set[str],
) -> Dict[str, object]:
    """
    Checks exact alignment between official qrels docnos, official query IDs,
    and document IDs observed in the corpus.
    """
    qrels_docnos = set(qrels_df["docno"].unique())
    missing_docnos = sorted(qrels_docnos - matched_qrels_docnos)

    rel_qids = set(qrels_df[qrels_df["label"] > 0]["qid"].unique())
    all_qids = set(queries_df["qid"].unique())
    eligible_qids = sorted(all_qids & rel_qids)
    excluded_qids = sorted(all_qids - rel_qids)

    return {
        "total_qrels_rows": len(qrels_df),
        "unique_qrels_docnos": len(qrels_docnos),
        "matched_qrels_docnos": len(qrels_docnos & matched_qrels_docnos),
        "missing_qrels_docnos_count": len(missing_docnos),
        "missing_qrels_docnos_sample": missing_docnos[:10],
        "total_official_queries": len(all_qids),
        "eligible_queries_count": len(eligible_qids),
        "excluded_queries_count": len(excluded_qids),
        "excluded_qids": excluded_qids,
    }
