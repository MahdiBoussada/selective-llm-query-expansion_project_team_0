import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time
import nltk
import pyterrier as pt

def get_french_stopwords():
    nltk.download("stopwords", quiet=True)
    from nltk.corpus import stopwords
    return sorted(set(stopwords.words("french")))

def finalize_singlepass_stopwords(index_dir: str, fr_stopwords: list[str]):
    """Persists custom French stopwords into data.properties when SINGLEPASS skips the cleanup hook."""
    idx = pt.IndexFactory.of(os.path.abspath(index_dir))
    pindex = pt.java.cast("org.terrier.structures.IndexOnDisk", idx)
    escaped = [t.replace(",", "\\,") for t in fr_stopwords]
    pindex.setIndexProperty("pyterrier.stopwords", ",".join(escaped))
    tp = str(pindex.getIndexProperty("termpipelines", ""))
    tp_ret = tp.replace(
        "org.terrier.python.PyTerrierCustomStopwordList$Indexing",
        "org.terrier.python.PyTerrierCustomStopwordList$Retrieval",
    )
    pindex.setIndexProperty("termpipelines", tp_ret)
    pindex.flush()
    pindex.close()

def report_index_statistics(index_dir: str, indexing_seconds: float):
    index = pt.IndexFactory.of(os.path.abspath(index_dir))
    stats = index.getCollectionStatistics()
    result = {
        "num_documents": int(stats.getNumberOfDocuments()),
        "vocabulary_size_unique_terms": int(stats.getNumberOfUniqueTerms()),
        "total_tokens": int(stats.getNumberOfTokens()),
        "total_postings_pointers": int(stats.getNumberOfPointers()),
        "avg_doc_length": float(stats.getAverageDocumentLength()),
        "indexing_duration_seconds": round(indexing_seconds, 2),
        "termpipelines": str(index.getIndexProperty("termpipelines", "")),
    }
    index.close()
    return result

def build_index(docs_glob: str, index_dir: str, mem_mb: int = 7000):
    if not pt.java.started():
        pt.java.set_memory_limit(mem_mb)
        pt.java.init()

    doc_files = sorted(f for f in glob.glob(docs_glob) if os.path.isfile(f))
    if not doc_files:
        raise FileNotFoundError(f"No document files matched: {docs_glob}")

    print(f"Found {len(doc_files)} French TREC document files.")
    os.makedirs(index_dir, exist_ok=True)

    fr_stopwords = get_french_stopwords()
    print(f"Loaded {len(fr_stopwords)} French stopwords (NLTK).")

    indexer = pt.TRECCollectionIndexer(
        os.path.abspath(index_dir),
        type=pt.IndexingType.SINGLEPASS,
        tokeniser=pt.terrier.TerrierTokeniser.utf,
        stopwords=fr_stopwords,
        stemmer="FrenchSnowballStemmer",
        meta={"docno": 32},
        blocks=False,
        overwrite=True,
        verbose=True,
        properties={"TrecDocTags.skip": "DOCHDR,DOCID"},
    )

    t0 = time.perf_counter()
    try:
        indexer.index(doc_files)
    except AttributeError as exc:
        if "getIndex" not in str(exc):
            raise
        finalize_singlepass_stopwords(index_dir, fr_stopwords)
    elapsed = time.perf_counter() - t0

    stats = report_index_statistics(index_dir, elapsed)
    java_ver = subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT).decode().splitlines()[0]
    stats["environment"] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "java": java_ver,
        "pyterrier": pt.__version__,
        "terrier": str(pt.java.autoclass("org.terrier.Version").VERSION),
        "indexing_type": "SINGLEPASS",
        "french_stopword_count": len(fr_stopwords),
        "stemmer": "FrenchSnowballStemmer",
        "tokeniser": "UTFTokeniser",
        "skipped_trec_tags": "DOCHDR,DOCID",
    }

    with open(os.path.join(index_dir, "index_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n=== INDEXING COMPLETE ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build shared LongEval 2024 French Terrier index.")
    parser.add_argument("--docs_glob", required=True, help="Glob matching French TREC files")
    parser.add_argument("--index_dir", default=os.path.expanduser("~/ir_project/longeval_french_index"))
    parser.add_argument("--mem_mb", type=int, default=7000, help="JVM heap memory in MB")
    args = parser.parse_args()
    build_index(args.docs_glob, args.index_dir, args.mem_mb)
