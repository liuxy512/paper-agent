"""Measure whether default comparison searches reach the annotated PDF evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.retrieval import DATASETS, ROOT, matches
from paper_agent import DEFAULT_PAPER_DIR, load_pdf_corpus
from paper_workbench.comparison import FIELDS

FILES = ("comparison_cases.json", "comparison_extra.json", "comparison_imported.json", "comparison_expanded.json")
BASELINE_PAGES = {
    "C01": ([2], [4]), "C02": ([2, 3], [9]), "C03": ([7, 8], [4, 6]),
    "C04": ([4, 5], [5, 6, 7, 9]), "C05": ([2, 3], [4, 5]),
    "C06": ([8, 9, 10], [7, 8]), "C07": ([9, 10], [6]),
    "C08": ([7], [10, 16]), "C09": ([10], [2, 3]), "C10": ([5, 6], [2, 3]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = [case for filename in FILES
             for case in json.loads((ROOT / filename).read_text(encoding="utf-8"))]
    anchors = {case["id"]: case for filename in DATASETS.values()
               for case in json.loads((ROOT / filename).read_text(encoding="utf-8"))}
    corpus = load_pdf_corpus(args.paper_dir, use_models=False)
    results = []
    for case in cases:
        expected = case.get("expected")
        if expected is None:
            expected = [{"paper": paper, "pages": pages}
                        for paper, pages in zip(case["papers"], BASELINE_PAGES[case["id"]], strict=True)]
        if [row["paper"] for row in expected] != case["papers"]:
            raise ValueError(f"{case['id']}: annotations do not match paper selection")
        for row in expected:
            paper_id, = (key for key, paper in corpus.papers.items()
                         if paper.source_file.endswith(row["paper"] + ".pdf"))
            if not all(1 <= page <= corpus.page_counts[paper_id] for page in row["pages"]):
                raise ValueError(f"{case['id']}: annotation page outside PDF")
            selected = {}
            for key, (_, chinese, english) in FIELDS.items():
                hits = corpus.rank_chunks(f"{case['focus']} {chinese}", (paper_id,), english)
                for hit in hits[:5 if key in ("method", "results") else 3]:
                    item = hit.evidence
                    selected[item.chunk_id] = item
            pages = sorted({item.page for item in selected.values()})
            anchor_hits = {}
            for anchor_id in row.get("retrieval_ids", []):
                anchor = anchors[anchor_id]
                if anchor["paper"] != corpus.papers[paper_id].source_file or anchor["page"] not in row["pages"]:
                    raise ValueError(f"{case['id']}: inconsistent annotation {anchor_id}")
                anchor_hits[anchor_id] = any(matches(item, anchor) for item in selected.values())
            category = case.get("category")
            if category is None:
                number = int(case["id"][1:])
                category = "extraction" if number <= 4 else "comparability" if number <= 7 else "boundary"
            results.append({"id": case["id"], "category": category, "paper": row["paper"],
                            "outcome": row.get("outcome"), "expected_pages": row["pages"], "retrieved_pages": pages,
                            "page_hit": bool(set(row["pages"]).intersection(pages)), "anchors": anchor_hits})
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases, {len(results)} paper rows, {sum(row['page_hit'] for row in results)} page hits")


if __name__ == "__main__":
    main()
