"""Run all comparison cases after a DeepSeek login in the local workbench."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from math import ceil
from os import environ
from pathlib import Path
from statistics import median
from threading import Event, Lock, Thread
from time import monotonic, sleep

from evals.comparison_retrieval import FILES
from evals.retrieval import ROOT
from paper_agent import DEFAULT_PAPER_DIR, build_paper_pipeline, load_pdf_corpus
from paper_workbench.__main__ import Workbench, WorkbenchServer
from paper_workbench.comparison import compare_papers


class LockedCorpus:
    """Serialize local retrieval and OCR while remote model calls overlap."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.lock = Lock()

    def __getattr__(self, name):
        return getattr(self.corpus, name)

    def rank_chunks(self, *args, **kwargs):
        with self.lock:
            return self.corpus.rank_chunks(*args, **kwargs)

    def read_visuals(self, *args, **kwargs):
        with self.lock:
            return self.corpus.read_visuals(*args, **kwargs)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_dialogue(case, paper_ids, corpus, config):
    pipeline = build_paper_pipeline(corpus, config, real_pdfs=True)
    evidence = {item.chunk_id: item for item in corpus.chunks}
    turns = []
    for turn in case["turns"]:
        scope = tuple(paper_ids[name] for name in turn.get("scope", []))
        answer = pipeline.ask(turn["question"], paper_scope=scope)
        trace = pipeline.last_trace
        if trace.model_status_code == 402:
            raise BalanceExhausted()
        by_id = evidence | corpus.visual_evidence
        cited = [by_id[key] for key in trace.cited_ids if key in by_id]
        expected = {paper_ids[item["paper"]]: item["pages"] for item in turn["expected"]}
        cite_pages = {}
        for item in cited:
            cite_pages.setdefault(item.paper_id, set()).add(item.page)
        expected_status = turn.get("status", "answered")
        status_ok = (trace.status in {"answered", "answered_with_correction"}
                     if expected_status == "answered" else trace.status == expected_status)
        actual_scope = set((trace.query_plan or {}).get("retrieval_scope", trace.retrieval_scope))
        scope_ok = actual_scope == set(expected) if expected else not trace.tool_calls
        pages_ok = set(cite_pages) == set(expected) and all(
            cite_pages[paper_id].intersection(pages) for paper_id, pages in expected.items())
        turns.append({"question": turn["question"], "answer": answer, "trace": asdict(trace),
                      "citations": [asdict(item) for item in cited], "expected": turn,
                      "automatic_checks": {"status": status_ok, "scope": scope_ok, "citation_pages": pages_ok}})
    return {"turns": turns}


class BalanceExhausted(RuntimeError):
    status_code = 402


def run_case(case, paper_ids, corpus, config, output, mode, paused):
    if paused.is_set():
        return None
    if mode == "direct":
        from evals.grade_live import direct_text_case

        record = direct_text_case(case, config, output)
        if record.get("status_code") == 402:
            paused.set()
        return record
    start = monotonic()
    completed = False
    record = {"case": {"id": case["id"]}, "mode": mode}
    if mode != "dialogues":
        record["case"].update(papers=case["papers"], focus=case["focus"])
    for attempt in range(1, 3):
        try:
            if mode == "dialogues":
                record["report"] = run_dialogue(case, paper_ids, corpus, config)
            else:
                record["report"] = compare_papers(corpus, config, paper_ids, case["focus"], mode=mode)
            completed = True
            break
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status == 402:
                paused.set()
            if attempt < 2 and status in (429, 500, 502, 503, 504):
                sleep(5)
                continue
            record.update(error=type(exc).__name__, status_code=status)
            break
    record.update(attempts=attempt, elapsed_seconds=round(monotonic() - start, 2))
    write_json(output / f"{case['id']}.json", record)
    print(f"{case['id']} {'OK' if completed else 'ERROR'} {record['elapsed_seconds']}s", flush=True)
    return record


def reusable(record, mode):
    report = record.get("report")
    if not report:
        return False
    if mode == "direct":
        return bool(report.get("answer"))
    if mode == "dialogues":
        return bool(report.get("turns")) and all(
            turn["trace"]["status"] != "model_error" for turn in report["turns"])
    return True


def run(workbench, cases, selections, output, workers, mode, grade_after=None, resume=False):
    while workbench.config is None:
        sleep(1)
    with workbench.lock:
        config = dict(workbench.config)
        corpus = LockedCorpus(workbench.corpus)
    if mode == "grade":
        from evals.grade_live import grade_complete

        grade_complete(grade_after, output, corpus, config, workers)
        return
    manifest = {
        "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "model": config["model"],
        "retrieval": corpus.retrieval_mode,
        "papers": len(corpus.papers),
        "chunks": len(corpus.chunks),
        "case_count": len(cases),
        "workers": workers,
        "mode": mode,
        "cases": [case["id"] for case in cases],
    }
    if resume:
        old = json.loads((output / "run.json").read_text(encoding="utf-8"))
        keys = ("model", "retrieval", "papers", "chunks", "workers", "mode", "cases")
        if any(old.get(key) != manifest[key] for key in keys):
            raise ValueError("当前模型、语料或评测配置与原批次不匹配")
    else:
        write_json(output / "run.json", manifest)
    start = monotonic()
    modes = {
        "ablation": ("direct", "bm25", "rag", "full"),
        "complete": ("direct", "bm25", "rag", "full", "dialogues"),
    }.get(mode, (mode,))
    summaries = {}
    paused = Event()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for variant in modes:
            variant_cases = [case for case in cases if ("turns" in case) == (variant == "dialogues")]
            variant_corpus = LockedCorpus(load_pdf_corpus(DEFAULT_PAPER_DIR, use_models=False)) if variant == "bm25" else corpus
            # Keep previous schema-based closed-book responses for inspection.
            subfolder = "direct-plain" if variant == "direct" else variant
            folder = output / subfolder if len(modes) > 1 else output
            folder.mkdir(exist_ok=True)
            records, todo = [], []
            for case in variant_cases:
                path = folder / f"{case['id']}.json"
                saved = json.loads(path.read_text(encoding="utf-8")) if resume and path.is_file() else {}
                if reusable(saved, variant):
                    records.append(saved)
                else:
                    todo.append(case)
            pending = [executor.submit(run_case, case, selections[case["id"]], variant_corpus, config, folder,
                                       variant, paused) for case in todo]
            records.extend(record for future in as_completed(pending) if (record := future.result()) is not None)
            reports = [record["report"] for record in records if reusable(record, variant)]
            times = sorted(record["elapsed_seconds"] for record in records)
            summary = {"completed_requests": len(reports), "failed_requests": len(variant_cases) - len(reports),
                       "p50_seconds": median(times) if times else None,
                       "p95_seconds": times[ceil(0.95 * len(times)) - 1] if times else None}
            if variant == "dialogues":
                checks = [[all(turn["automatic_checks"].values()) for turn in report["turns"]] for report in reports]
                summary.update(automatic_turn_checks_passed=sum(map(sum, checks)),
                               automatic_sessions_passed=sum(map(all, checks)),
                               total_turns=sum(len(case["turns"]) for case in variant_cases))
            else:
                usages = [report["trace"]["usage"] for report in reports]
                summary.update(
                    reports_with_processing_errors=sum(
                        bool(report["trace"].get("plan_error")) or any(row.get("status") == "error" for row in report["rows"])
                        for report in reports),
                    model_calls=sum(usage["model_calls"] for usage in usages),
                    calls_with_usage=sum(usage["calls_with_usage"] for usage in usages),
                )
                for key in ("input_tokens", "output_tokens"):
                    counts = [usage[key] for usage in usages if usage[key] is not None]
                    summary[key] = sum(counts) if counts else None
            summaries[variant] = summary
            write_json(folder / "summary.json", summary)
            write_json(output / "progress.json", {"variants": summaries, "paused_status_code": 402 if paused.is_set() else None})
            if paused.is_set():
                print("PAUSED HTTP 402. Results saved. Resume after balance is available.", flush=True)
                return
            print(f"COMPLETE {variant} {len(reports)}/{len(variant_cases)} requests. Grade answer facts against the references.",
                  flush=True)
    completion = summaries[mode] if len(modes) == 1 else {"variants": summaries}
    completion["elapsed_seconds"] = round(monotonic() - start, 2)
    write_json(output / "completion.json", completion)
    if mode == "complete":
        from evals.grade_live import grade_complete

        grade_complete(output, output / "direct-plain", corpus, config, workers)
    if grade_after:
        while not (grade_after / "completion.json").is_file():
            sleep(10)
        from evals.grade_live import grade_complete

        grade_complete(grade_after, output, corpus, config, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--mode", choices=("full", "rag", "bm25", "direct", "ablation", "dialogues", "complete", "grade"),
                        default="full")
    parser.add_argument("--case", action="append", help="Run only the specified ID. Repeat for multiple cases.")
    parser.add_argument("--grade-after", type=Path, help="Grade a complete batch using this replacement direct run.")
    parser.add_argument("--resume", action="store_true", help="Resume a complete batch using saved usable results.")
    parser.add_argument("--check", action="store_true", help="Validate case IDs and paper selections without login.")
    args = parser.parse_args()
    if args.resume and (args.mode != "complete" or args.case or not (args.output / "run.json").is_file()):
        parser.error("--resume requires --mode complete and the original batch directory")
    if args.mode == "grade":
        if not args.grade_after or not (args.grade_after / "completion.json").is_file() or args.case:
            parser.error("grading requires --grade-after pointing to a completed full batch")
        from evals.grade_live import comparison_cases
        comparison_cases()
    elif args.grade_after and (args.mode != "direct" or args.case or not (args.grade_after / "run.json").is_file()):
        parser.error("--grade-after requires a full direct run and an existing complete batch")
    filenames = {
        "dialogues": ("dialogue_cases.json",), "complete": (*FILES, "dialogue_cases.json"),
    }.get(args.mode, FILES)
    cases = [case for filename in filenames
             for case in json.loads((ROOT / filename).read_text(encoding="utf-8"))]
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    workbench = Workbench(DEFAULT_PAPER_DIR)
    selections = {}
    for case in cases:
        def resolve(name):
            matches = [key for key, paper in workbench.corpus.papers.items()
                       if paper.source_file.endswith(name + ".pdf")]
            if len(matches) != 1:
                raise ValueError(f"{case['id']}: cannot resolve paper {name}")
            return matches[0]

        case_id = case["id"]
        if case_id in selections:
            raise ValueError(f"Duplicate case ID: {case_id}")
        if "turns" in case:
            names = {name for turn in case["turns"] for name in turn.get("scope", [])}
            names.update(item["paper"] for turn in case["turns"] for item in turn["expected"])
            selections[case_id] = {name: resolve(name) for name in names}
            for turn in case["turns"]:
                for item in turn["expected"]:
                    page_count = workbench.corpus.page_counts[selections[case_id][item["paper"]]]
                    if not item["pages"] or not all(1 <= page <= page_count for page in item["pages"]):
                        raise ValueError(f"{case_id}: expected evidence page is outside the PDF")
        else:
            selections[case_id] = tuple(resolve(name) for name in case["papers"])
    if args.check:
        comparisons = [case for case in cases if "turns" not in case]
        dialogues = [case for case in cases if "turns" in case]
        if comparisons:
            print(f"Verified {len(comparisons)} comparison cases and {sum(len(c['papers']) for c in comparisons)} paper selections.")
        if dialogues:
            print(f"Verified {len(dialogues)} dialogues and {sum(len(c['turns']) for c in dialogues)} turns.")
        return
    if not args.resume and any(args.output.rglob("[CD][0-9][0-9].json")):
        raise SystemExit("Output already contains case records. Use a fresh output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    if key := environ.get("DEEPSEEK_API_KEY", "").strip():
        workbench.connect(key)
        run(workbench, cases, selections, args.output, args.workers, args.mode, args.grade_after, args.resume)
        return
    with WorkbenchServer(args.port, workbench) as server:
        print(f"{server.origin} | {len(cases)} cases | waiting for DeepSeek connection", flush=True)
        Thread(target=run, args=(workbench, cases, selections, args.output, args.workers, args.mode, args.grade_after, args.resume),
               daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
