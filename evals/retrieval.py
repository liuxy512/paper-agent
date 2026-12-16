"""Run the original or expanded retrieval benchmark."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from paper_agent import DEFAULT_PAPER_DIR, Evidence, load_pdf_corpus
from paper_corpus import LEXICAL_TOKENIZERS
from paper_qdrant import QdrantConfig

ROOT = Path(__file__).parent
DATASETS = {
    "baseline": "retrieval.json",
    "extra": "retrieval_extra.json",
    "imported": "retrieval_imported.json",
    "expanded": "retrieval_expanded.json",
}
HOLDOUT = "retrieval_holdout.json"


def normalized(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def matches(item: Evidence, case: dict) -> bool:
    return item.source_file == case["paper"] and item.page == case["page"] and (
        normalized(case["anchor"]) in normalized(item.text)
    )


def summarize(results: list[dict]) -> dict:
    count = len(results)
    latencies = sorted(item["seconds"] for item in results)
    return {"count": count, "hit_count": sum(bool(item["rank"]) for item in results),
            "mrr_at_5": sum(1 / item["rank"] for item in results if item["rank"]) / count,
            "p50_ms": round(latencies[ceil(count * .50) - 1] * 1000, 1),
            "p95_ms": round(latencies[ceil(count * .95) - 1] * 1000, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="论文证据检索评测")
    parser.add_argument("--set", choices=(*DATASETS, "all", "holdout", "combined"), default="baseline")
    parser.add_argument("--scope", choices=("known-paper", "corpus", "both"), default="known-paper")
    parser.add_argument("--mode", choices=("hybrid", "bm25", "qdrant"), default="hybrid")
    parser.add_argument("--no-rerank", action="store_true", help="关闭重排，便于对比向量后端")
    parser.add_argument("--dense-only", action="store_true", help="仅测试向量召回，跳过 BM25 和重排")
    parser.add_argument("--cases-file", type=Path, help="独立语料的页码标注题集")
    parser.add_argument("--quiet", action="store_true", help="只打印汇总")
    parser.add_argument("--tokenizer", choices=LEXICAL_TOKENIZERS, default="bigram")
    parser.add_argument("--parent-child", action="store_true")
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = {**DATASETS, "holdout": HOLDOUT}
    sets = {"all": DATASETS, "combined": catalog}
    datasets = sets.get(args.set, (args.set,))
    files = {name: ROOT / catalog[name] for name in datasets} if args.cases_file is None else {"custom": args.cases_file}
    cases = [(name, case) for name, path in files.items() for case in json.loads(path.read_text(encoding="utf-8"))]
    if not cases or len({case["id"] for _, case in cases}) != len(cases):
        parser.error("评测题集需要包含至少一条记录，且题号不可重复。")
    if args.dense_only and args.mode == "bm25":
        parser.error("--dense-only 需要使用 hybrid（FAISS）或 qdrant 模式。")
    qdrant = QdrantConfig.from_env() if args.mode == "qdrant" else None
    if args.mode == "qdrant" and qdrant is None:
        parser.error("请配置 PAPER_QDRANT_URL、PAPER_QDRANT_COLLECTION 和 PAPER_QDRANT_API_KEY。")
    start = perf_counter()
    corpus = load_pdf_corpus(args.paper_dir, use_models=args.mode == "hybrid", tokenizer=args.tokenizer,
                             parent_child=args.parent_child, qdrant=qdrant,
                             use_reranker=not (args.no_rerank or args.dense_only))
    corpus.prepare_vectors()
    if qdrant and corpus.vector_status != "ready":
        raise SystemExit(f"Qdrant 未就绪：{corpus.vector_status}")
    if args.mode == "hybrid" and corpus.vector_status != "local":
        raise SystemExit("FAISS 向量检索未就绪，请检查本地 E5 模型。")
    index_seconds = perf_counter() - start
    by_file = {paper.source_file: paper.paper_id for paper in corpus.papers.values()}
    by_page = defaultdict(list)
    for chunk in corpus.chunks:
        by_page[chunk.source_file, chunk.page].append(chunk)
    if unknown := [case["id"] for _, case in cases
                   if not any(matches(chunk, case) for chunk in by_page[case["paper"], case["page"]])]:
        raise SystemExit("语料缺少已标注的证据片段：" + ", ".join(unknown))

    scopes = ("known-paper", "corpus") if args.scope == "both" else (args.scope,)
    dense_label = "E5 / Qdrant" if qdrant else "E5 / FAISS"
    retrieval = dense_label if args.dense_only else corpus.retrieval_mode
    report = {"retrieval": retrieval, "tokenizer": corpus.tokenizer_mode,
              "parent_child": corpus.parent_child, "indexed_chunks": corpus.indexed_chunk_count,
              "papers": len(by_file), "chunks": len(corpus.chunks), "vector_status": corpus.vector_status,
              "pages": sum(corpus.page_counts.values()), "index_seconds": round(index_seconds, 3),
              "scopes": {}}
    for scope_name in scopes:
        print(f"检索方式：{retrieval} | 题集：{args.cases_file or args.set} | 范围：{scope_name}")
        results = []
        groups = defaultdict(list)
        for name, case in cases:
            scope = (by_file[case["paper"]],) if scope_name == "known-paper" else ()
            start = perf_counter()
            hits = corpus.rank_chunks(case["question"], scope, case.get("english_query", ""),
                                      dense_only=args.dense_only)
            if qdrant and corpus.vector_status != "ready":
                raise SystemExit(f"{case['id']}：Qdrant 在评测中降级，评测已停止。")
            seconds = perf_counter() - start
            top = [hit.evidence for hit in hits[:5]]
            rank = next((i for i, item in enumerate(top, 1) if matches(item, case)), 0)
            results.append({"id": case["id"], "dataset": name, "rank": rank, "seconds": round(seconds, 4),
                            "top": [{"paper": hit.evidence.source_file, "page": hit.evidence.page,
                                     "id": hit.evidence.chunk_id,
                                     **({"matched_child_id": hit.matched_child.chunk_id,
                                         "child_contains_anchor": matches(hit.matched_child, case)}
                                        if hit.matched_child is not None else {})}
                                    for hit in hits[:5]]})
            groups[case.get("group", name)].append(results[-1])
            if not args.quiet:
                result = f"第 {rank} 位" if rank else "未命中"
                sources = ", ".join(str(item.page) if scope else f"{item.source_file} p{item.page}" for item in top)
                print(f"{case['id']} {result} | 标注页 {case['page']} | 前 5 [{sources}] | {case['question']}")

        stats = summarize(results)
        report["scopes"][scope_name] = {**stats, "cases": results,
                                        "groups": {name: summarize(rows) for name, rows in groups.items()}}
        count, hit_count = stats["count"], stats["hit_count"]
        print(f"Hit@5 {hit_count}/{count} ({hit_count / count:.1%}) | "
              f"MRR@5 {stats['mrr_at_5']:.3f} | P95 {stats['p95_ms']:.1f} ms")
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
