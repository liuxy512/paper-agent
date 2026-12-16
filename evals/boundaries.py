"""Exercise workbench contracts with local PDFs and scripted model responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from paper_agent import DEFAULT_PAPER_DIR, Draft, citation_issue
from paper_tools import execute_tool
from paper_workbench import comparison
from paper_workbench.__main__ import MAX_PDF_SIZE, Workbench
from paper_workbench.comparison_evidence import check_result, comparison_verdict


def pdf_bytes(text: str = "", *, encrypted: bool = False) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((40, 40), text)
        if encrypted:
            return document.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="evaluation")
        return document.tobytes()


def rejected(operation, message: str) -> bool:
    try:
        operation()
    except ValueError as error:
        return message in str(error)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = []

    def check(name, operation):
        try:
            passed = bool(operation())
            error = "" if passed else "Observed behavior differs from the expected contract."
        except Exception as exc:
            passed = False
            error = f"{type(exc).__name__}: {exc}"
        results.append({"name": name, "passed": passed, "detail": error})
        print(f"{'PASS' if passed else 'FAIL'} {name} {error}")

    workbench = Workbench(args.paper_dir)
    corpus = workbench.corpus
    papers = list(corpus.papers)
    first, second = papers[:2]
    check("all PDFs yield indexed text",
          lambda: len(papers) == len(list(args.paper_dir.glob("*.pdf"))) and all(corpus.chunk_counts.values()))
    check("out-of-domain lookup has no evidence",
          lambda: workbench.ask("Neptune orbital period Triton")["trace"]["status"] == "no_evidence")
    check("punctuation-only lookup has no evidence",
          lambda: workbench.ask("！？")["trace"]["status"] == "no_evidence")
    check("unknown scope rejected", lambda: rejected(lambda: workbench.ask("故障", ["invalid"]), "无效论文"))
    check("string scope rejected", lambda: rejected(lambda: workbench.paper_scope(first), "无效论文"))
    check("explicit out-of-scope paper rejected",
          lambda: workbench.ask(corpus.papers[second].source_file.removesuffix(".pdf"), [first])["trace"]["status"]
          == "outside_paper_scope")
    check("duplicate scope IDs collapsed", lambda: workbench.paper_scope([first, first]) == (first,))
    check("empty scope searches all", lambda: workbench.paper_scope([]) == ())
    check("one comparison paper rejected", lambda: rejected(lambda: workbench.compare("", [first]), "2 至 8"))
    check("duplicate selection cannot satisfy the minimum comparison size",
          lambda: rejected(lambda: workbench.compare("", [first, first]), "2 至 8"))
    check("nine comparison papers rejected", lambda: rejected(lambda: workbench.compare("", papers[:9]), "2 至 8"))
    check("two and eight papers accepted by comparison limit",
          lambda: all(rejected(lambda: workbench.compare("", papers[:n]), "请先连接") for n in (2, 8)))

    check("page zero rejected", lambda: "error" in execute_tool(corpus, "read_page", {"paper_id": first, "page": 0})[0])
    check("boolean page rejected",
          lambda: "error" in execute_tool(corpus, "read_page", {"paper_id": first, "page": True})[0])
    check("out-of-range PDF page yields no evidence",
          lambda: not execute_tool(corpus, "read_page", {"paper_id": first, "page": corpus.page_counts[first] + 1})[1])
    check("read_page obeys scope",
          lambda: "error" in execute_tool(corpus, "read_page", {"paper_id": second, "page": 1}, (first,))[0])
    check("retrieval obeys scope",
          lambda: "error" in execute_tool(corpus, "retrieve_chunks", {"query": "故障", "paper_ids": [second]}, (first,))[0])
    check("whitespace-only tool query rejected",
          lambda: "error" in execute_tool(corpus, "retrieve_chunks", {"query": " "})[0])
    check("tool query above character limit rejected",
          lambda: "error" in execute_tool(corpus, "retrieve_chunks", {"query": "x" * 501})[0])
    def visuals(author, page):
        paper_id, = (key for key, paper in corpus.papers.items() if paper.source_file.endswith(author + ".pdf"))
        _, evidence = execute_tool(corpus, "read_page", {"paper_id": paper_id, "page": page}, (paper_id,))
        return [item for item in evidence if item.kind != "text" and item.page == page and item.paper_id == paper_id]

    check("native table preserves prediction horizon and full-model row",
          lambda: any(item.kind == "native_table" and "192" in item.text.splitlines()[1]
                      and any("FA-iTransformer" in line and "0.355" in line for line in item.text.splitlines())
                      for item in visuals("刘世俊", 6)))
    check("native table preserves ACC and AUC columns",
          lambda: any(item.kind == "native_table" and "ACC | PPV | TPR | F1 | AUC" in item.text
                      and any("93.8" in line and "0.952" in line for line in item.text.splitlines())
                      for item in visuals("车相昊", 3)))
    check("figure OCR preserves caption and printed task value",
          lambda: any(item.kind == "figure_ocr" and "图6" in item.text and "86.6%" in item.text
                      for item in visuals("王林军", 6)))

    check("valid citations pass", lambda: citation_issue(Draft("Supported [a-01]", ("a-01",)), {"a-01"}) is None)
    check("foreign citations rejected",
          lambda: citation_issue(Draft("Unsupported [a-01]", ("a-01",)), {"b-01"}) == "citation_not_retrieved_this_turn")
    check("citation list mismatch rejected",
          lambda: citation_issue(Draft("Supported [a-01]", ("b-01",)), {"a-01", "b-01"}) == "citation_list_mismatch")
    check("premise correction requires its own inline citation",
          lambda: citation_issue(Draft("Supported [a-01]", ("a-01",), premise_correction="Correction"),
                                 {"a-01"}) == "missing_correction_citation")

    item = next(item for item in corpus.chunks if "年均非计划停机时间减少700h" in item.text)
    source = {item.chunk_id: item}
    claim = {"conditions": {"metric": "年均非计划停机减少"}, "value": "700",
             "description": "年均非计划停机减少 700 小时",
             "quotes": [{"chunk_id": item.chunk_id, "quote": "年均非计划停机时间减少700h"}]}
    check("printed value accepted", lambda: check_result(claim, {}, source, True)[0] is not None)
    check("fabricated value rejected", lambda: check_result({**claim, "value": "1700"}, {}, source, True)[0] is None)
    check("substituted metric rejected",
          lambda: check_result(claim, {"metric": "实施后剩余停机时间"}, source, True)[0] is None)
    check("fabricated quote rejected",
          lambda: check_result({**claim, "quotes": [{"chunk_id": item.chunk_id, "quote": "并不存在的原文"}]},
                               {}, source, True)[0] is None)
    check("required number cannot be left empty",
          lambda: check_result({**claim, "value": None}, {}, source, True)[0] is None)
    check("unit-bearing printed value accepted",
          lambda: check_result({**claim, "value": "700h"}, {}, source, True)[0] is not None)
    check("substituted unit rejected",
          lambda: check_result({**claim, "value": "700min"}, {}, source, True)[0] is None)
    check("a shorter unit does not match inside a different printed unit",
          lambda: check_result({**claim, "value": "700h/年"}, {}, source, True)[0] is None)
    warning = next(item for item in corpus.chunks if "提供16 分钟的提前预警时间" in item.text)
    warning_claim = {"value": "16 分钟", "description": "案例提前预警时间",
                     "quotes": [{"chunk_id": warning.chunk_id, "quote": "提供16 分钟的提前预警时间"}]}
    check("printed Chinese time unit accepted",
          lambda: check_result(warning_claim, {}, {warning.chunk_id: warning}, True)[0] is not None)
    check("missing results prevent direct comparison",
          lambda: comparison_verdict([{"cells": {"results": {}}}] * 2)["status"] == "insufficient_evidence")
    profile = {"task": "bearing diagnosis", "dataset": "CWRU", "metric": "accuracy",
               "protocol": "fixed test split", "aggregation": "single test set"}
    same_protocol_rows = [{"cells": {"results": {"measurements": [{"conditions": profile}]}}}] * 2
    check("matching documented experiment profiles allow comparison",
          lambda: comparison_verdict(same_protocol_rows)["status"] == "comparable")

    def scripted_model(_config, prompt, payload):
        if prompt == comparison.PLAN_PROMPT:
            return {"require_number": True, "compare_results": True}
        if prompt == comparison.RESULT_PROMPT:
            return {"measurements": [claim]} if item.chunk_id in {entry["chunk_id"] for entry in payload["evidence"]} else {}
        if prompt == comparison.VERIFY_PROMPT:
            return {"supported": [0]}
        return {}

    def compare_missing():
        ids = [item.paper_id, second]
        with patch.object(comparison, "model_json", side_effect=scripted_model):
            report = comparison.compare_papers(corpus, {}, tuple(ids), "年均非计划停机时间减少多少小时？")
        left, right = [row["cells"]["results"] for row in report["rows"]]
        return ("700" in left["text"] and not right["text"] and not right["sources"]
                and report["verdict"]["status"] == "insufficient_evidence")

    check("scoped comparison keeps supported row and leaves other row empty", compare_missing)
    with TemporaryDirectory(prefix="paper-boundaries-", dir=args.output.parent if args.output else None) as folder:
        path = Path(folder)
        content = pdf_bytes("Baseline PDF about machine diagnostics")
        (path / "baseline.pdf").write_bytes(content)
        (path / "maintenance.pdf").write_bytes(pdf_bytes("Predictive maintenance scheduling"))
        (path / "bearings.pdf").write_bytes(pdf_bytes("Bearing vibration and degradation"))
        fixture = Workbench(path)
        check("reserved Windows PDF name rejected",
              lambda: rejected(lambda: fixture.import_pdf("CON.pdf", content), "文件名"))
        check("non-PDF filename rejected despite valid contents",
              lambda: rejected(lambda: fixture.import_pdf("notes.txt", content), "文件名"))
        check("duplicate bytes under another filename are skipped",
              lambda: fixture.import_pdf("copy.pdf", content)["duplicate"] and not (path / "copy.pdf").exists())
        alternate = pdf_bytes("Second document about experimental evidence")
        check("same filename with different bytes is rejected",
              lambda: rejected(lambda: fixture.import_pdf("baseline.pdf", alternate), "同名"))
        check("empty upload rejected", lambda: rejected(lambda: fixture.import_pdf("empty.pdf", b""), "格式"))
        check("non-PDF bytes rejected", lambda: rejected(lambda: fixture.import_pdf("invalid.pdf", b"invalid"), "格式"))
        check("corrupt PDF rejected without persisting",
              lambda: rejected(lambda: fixture.import_pdf("broken.pdf", b"%PDF-1.7\nnot-a-pdf"), "无法读取")
              and not (path / "broken.pdf").exists())
        check("image-only PDF rejected without persisting",
              lambda: rejected(lambda: fixture.import_pdf("image-only.pdf", pdf_bytes()), "没有可索引文本")
              and not (path / "image-only.pdf").exists())
        check("encrypted PDF rejected without persisting",
              lambda: rejected(lambda: fixture.import_pdf("locked.pdf", pdf_bytes("Locked", encrypted=True)), "密码")
              and not (path / "locked.pdf").exists())
        check("oversized upload rejected",
              lambda: rejected(lambda: fixture.import_pdf("large.pdf", b"%PDF-" + bytes(MAX_PDF_SIZE)), "30 MB"))
        check("valid PDF indexed immediately",
              lambda: not fixture.import_pdf("added.pdf", alternate)["duplicate"]
              and any(row["name"] == "added.pdf" for row in fixture.state()["papers"])
              and any(row["source_file"] == "added.pdf" for row in fixture.ask("experimental evidence")["evidence"]))
        check("30 MiB PDF accepted at the size limit",
              lambda: not fixture.import_pdf("limit.pdf", alternate + b" " * (MAX_PDF_SIZE - len(alternate)))["duplicate"])
    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(result['passed'] for result in results)}/{len(results)}")
    raise SystemExit(any(not result["passed"] for result in results))


if __name__ == "__main__":
    main()
