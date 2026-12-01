import argparse
import json
import os
import re
import time
import numpy as np
import pandas as pd
import pyterrier as pt

METRICS = ["map", "P_5", "recall_5", "ndcg_cut_5"]

def init_pyterrier(mem_mb: int = 4000):
    if not pt.java.started():
        pt.java.set_memory_limit(mem_mb)
        pt.java.init()

def sanitize_french_query(text: str) -> str:
    """Removes TerrierQL-breaking punctuation while preserving Unicode French letters and digits."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE).replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip().lower()

def load_queries(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if "<top>" in content:
        nums = re.findall(r"<num>\s*(.*?)\s*</num>", content, flags=re.DOTALL)
        titles = re.findall(r"<title>\s*(.*?)\s*</title>", content, flags=re.DOTALL)
        df = pd.DataFrame({"qid": [n.strip() for n in nums], "query": [t.strip() for t in titles]})
    else:
        df = pd.read_csv(path, sep="\t", header=None, names=["qid", "query"], dtype=str)
        df["qid"] = df["qid"].str.strip()
        df["query"] = df["query"].str.strip()
    df["raw_query"] = df["query"]
    df["query"] = df["query"].apply(sanitize_french_query)
    return df

def load_qrels(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep=r"\s+", header=None,
        names=["qid", "iter", "docno", "label"],
        dtype={"qid": str, "iter": str, "docno": str, "label": int}
    )
    return df[["qid", "docno", "label"]]

def load_bm25_retriever(index_dir: str, k1: float = 1.2, b: float = 0.75, num_results: int = 1000):
    index_ref = pt.IndexRef.of(os.path.abspath(index_dir))
    index = pt.IndexFactory.of(index_ref)
    bm25 = pt.terrier.Retriever(
        index,
        wmodel="BM25",
        tokeniser=pt.terrier.TerrierTokeniser.utf,
        controls={"bm25.k_1": k1, "bm25.b": b},
        num_results=num_results,
    )
    return index, bm25

def evaluate_run(run_df: pd.DataFrame, qrels_df: pd.DataFrame):
    rel_qids = set(qrels_df[qrels_df["label"] > 0]["qid"].unique())
    eval_qids = sorted(set(run_df["qid"].unique()) & rel_qids)
    excluded_qids = sorted(set(run_df["qid"].unique()) - set(eval_qids))

    filtered_run = run_df[run_df["qid"].isin(eval_qids)].copy()
    filtered_qrels = qrels_df[qrels_df["qid"].isin(eval_qids)].copy()

    agg = pt.Evaluate(filtered_run, filtered_qrels, metrics=METRICS)
    per_query = pt.Evaluate(filtered_run, filtered_qrels, metrics=METRICS, perquery=True)

    pq_rows = [{
        "qid": qid,
        "P@5": scores["P_5"],
        "R@5": scores["recall_5"],
        "AP": scores["map"],
        "NDCG@5": scores["ndcg_cut_5"],
    } for qid, scores in sorted(per_query.items())]

    return agg, pd.DataFrame(pq_rows), excluded_qids

def run_and_time_retrieval(bm25, topics_df: pd.DataFrame, warmup_runs: int = 3):
    sample = topics_df.head(min(5, len(topics_df)))[["qid", "query"]]
    for _ in range(warmup_runs):
        _ = bm25.transform(sample)

    all_runs, latencies_ms = [], []
    for _, row in topics_df.iterrows():
        qdf = pd.DataFrame([{"qid": row["qid"], "query": row["query"]}])
        t0 = time.perf_counter()
        res = bm25.transform(qdf)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append({"qid": row["qid"], "retrieval_time_ms": round(dt_ms, 3)})
        all_runs.append(res)

    run_df = pd.concat(all_runs, ignore_index=True) if all_runs else pd.DataFrame(columns=["qid", "docno", "rank", "score"])
    return run_df, pd.DataFrame(latencies_ms)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shared BM25 retrieval and evaluation script.")
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--qids_csv", default=None)
    parser.add_argument("--team", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out_dir", default="./outputs/eval")
    args = parser.parse_args()

    init_pyterrier()
    os.makedirs(args.out_dir, exist_ok=True)

    topics_df = load_queries(args.queries)
    qrels_df = load_qrels(args.qrels)

    if args.qids_csv:
        alloc = pd.read_csv(args.qids_csv, dtype=str)
        if args.team:
            alloc = alloc[alloc["team"] == args.team]
        topics_df = topics_df[topics_df["qid"].isin(set(alloc["qid"]))].copy()

    if args.limit:
        topics_df = topics_df.head(args.limit).copy()

    _, bm25 = load_bm25_retriever(args.index_dir)
    run_df, lat_df = run_and_time_retrieval(bm25, topics_df)
    agg, pq_df, excluded_qids = evaluate_run(run_df, qrels_df)

    pq_df.merge(lat_df, on="qid", how="left").to_csv(os.path.join(args.out_dir, "per_query_metrics.csv"), index=False)
    run_df.to_csv(os.path.join(args.out_dir, "bm25_run.csv"), index=False)

    summary = {
        "num_queries_evaluated": len(pq_df),
        "excluded_qids": excluded_qids,
        "MAP": round(float(agg["map"]), 4),
        "Mean_P@5": round(float(agg["P_5"]), 4),
        "Mean_R@5": round(float(agg["recall_5"]), 4),
        "Mean_NDCG@5": round(float(agg["ndcg_cut_5"]), 4),
        "mean_retrieval_ms": round(float(lat_df["retrieval_time_ms"].mean()), 2),
        "median_retrieval_ms": round(float(lat_df["retrieval_time_ms"].median()), 2),
        "p95_retrieval_ms": round(float(np.percentile(lat_df["retrieval_time_ms"], 95)), 2),
    }
    with open(os.path.join(args.out_dir, "aggregate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
