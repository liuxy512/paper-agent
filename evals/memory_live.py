"""Paired live DeepSeek evaluation of recent, full and compact session history."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
from math import ceil
from pathlib import Path
import re
from statistics import mean
from threading import Event
from time import monotonic, sleep
import unicodedata

from evals.comparison_live import LockedCorpus, write_json
from paper_agent import Evidence, GroundedTurn, PaperRef, TurnTrace, build_paper_pipeline

MODES = ("recent", "full", "compact")
HERE = Path(__file__).resolve().parent
ANSWERED = {"answered", "answered_with_correction"}
TRANSIENT = {408, 409, 429, 500, 502, 503, 504}


def test_turn(question, paper, pages, patterns, group, **details):
    return {"question": question, "paper": paper, "pages": pages, "patterns": patterns,
            "group": group, **details}


def load_cases():
    design = json.loads((HERE / "memory_scenarios.json").read_text(encoding="utf-8"))
    cases = []
    for index, row in enumerate(design["scenarios"]):
        (paper, length, seed_pages, seed_question, seed_facts, old_pages, old_question,
         old_facts, next_pages, next_question, next_facts) = row
        interludes = design["interludes"][index:] + design["interludes"][:index]
        alternates = islice((item for item in interludes if item[0] != paper), length - 4)
        turns = [test_turn(seed_question, paper, seed_pages, seed_facts, "seed")]
        turns.extend(test_turn(question, name, [page], facts, "interlude")
                     for name, page, question, facts in alternates)
        turns.append(test_turn(old_question, paper, old_pages, old_facts,
                               "older_turn", requires_turn=1))
        turns.append(test_turn(next_question, paper, next_pages, next_facts, "follow_up"))
        if index % 4 == 0:
            turns.append(test_turn("回到第2轮，按那一轮的原问题重新核对，只给对应的结论。",
                                   turns[1]["paper"], turns[1]["pages"], turns[1]["patterns"],
                                   "older_turn", requires_turn=2))
        elif index % 4 == 1:
            outside = turns[1]
            turns.append(test_turn(outside["question"], None, [], [], "scope_boundary",
                                   scope=[paper], outside_paper=outside["paper"],
                                   expected_status="outside_paper_scope"))
        elif index % 4 == 2:
            turns.append(test_turn("这篇论文有没有报告在火星低压环境下外部验证的准确率？只核对当前论文。",
                                   None, [], [], "unsupported", scope=[paper],
                                   expected_status="insufficient_evidence"))
        else:
            outside = turns[1]
            turns.append(test_turn(outside["question"], outside["paper"], outside["pages"],
                                   outside["patterns"], "explicit_switch"))
        if len(turns) != length:
            raise ValueError(f"Invalid dialogue length for {paper}")
        cases.append({"id": f"L{index + 1:02}", "turns": turns})
    short = json.loads((HERE / "dialogue_cases.json").read_text(encoding="utf-8"))
    return cases, short


def validate_cases(cases, short, corpus):
    aliases = {item["paper"] for case in cases for item in case["turns"] if item["paper"]}
    aliases.update(name for case in (*cases, *short) for item in case["turns"] for name in item.get("scope", []))
    aliases.update(item["paper"] for case in short for turn in case["turns"] for item in turn["expected"])
    paper_ids = {}
    for alias in aliases:
        matches = [key for key, paper in corpus.papers.items() if paper.source_file.endswith(alias + ".pdf")]
        if len(matches) != 1:
            raise ValueError(f"Expected one PDF for {alias}")
        paper_ids[alias] = matches[0]
    for case in (*cases, *short):
        for number, turn in enumerate(case["turns"], 1):
            for pattern in turn.get("patterns", ()):
                re.compile(pattern, re.I)
            if (earlier := turn.get("requires_turn")) is not None and number - earlier <= 7:
                raise ValueError(f"{case['id']}:{number} cannot exercise a six-turn window")
            targets = turn.get("expected", [turn] if turn.get("paper") else [])
            for target in targets:
                if not all(1 <= page <= corpus.page_counts[paper_ids[target["paper"]]] for page in target["pages"]):
                    raise ValueError(f"{case['id']}:{number} has an invalid evidence page")
    return paper_ids


def fact_match(answer, patterns):
    clean = unicodedata.normalize("NFKC", answer).replace("−", "-").replace("–", "-")
    for pattern in patterns:
        if pattern[0].isdigit():
            pattern = rf"(?<![\d.])(?:{pattern})(?!\d|\.\d)"
        if re.search(pattern, clean, re.I) is None:
            return False
    return True


def score_turn(turn, answer, trace, citations, paper_ids):
    body = answer.rsplit("\n\n引用\n", 1)[0]
    body = re.sub(r"\[pdf-[0-9a-f]+-p\d+-c\d+\]", "", body)
    targets = turn.get("expected", [turn] if turn.get("paper") else [])
    expected = {paper_ids[item["paper"]]: set(item["pages"]) for item in targets}
    status = turn.get("expected_status", turn.get("status", "answered"))
    status_ok = trace.status in ANSWERED if status == "answered" else trace.status == status
    scope = set((trace.query_plan or {}).get("retrieval_scope", trace.retrieval_scope))
    cited = {}
    for item in citations:
        cited.setdefault(item.paper_id, set()).add(item.page)
    pages_ok = set(cited) == set(expected) and all(expected[key] & cited[key] for key in expected)
    if expected:
        scope_ok = scope == set(expected)
    elif status == "outside_paper_scope":
        scope_ok = not trace.tool_calls
    else:
        scope_ok = bool(scope) and scope <= {paper_ids[name] for name in turn.get("scope", ())}
    return {"status": status_ok, "scope": scope_ok, "citation_pages": pages_ok,
            "facts": fact_match(body, turn["patterns"]) if targets and "patterns" in turn else None}


def restore_turn(pipeline, saved):
    trace = saved["trace"]
    citations = [Evidence(**item) for item in saved["citations"]]
    if citations:
        papers = tuple(dict.fromkeys(PaperRef(item.paper_id, item.source_file or item.title) for item in citations))
        body = saved["answer"].rsplit("\n\n引用\n", 1)[0]
        if trace.get("retry_query") and body.startswith("已补检一次。\n\n"):
            body = body.removeprefix("已补检一次。\n\n")
        pipeline.memory.remember(
            GroundedTurn(trace["turn_id"], saved["question"][:600], body[:800], papers),
            (trace.get("query_plan") or {}).get("query", saved["question"]), tuple(citations),
        )
    elif trace["status"] != "outside_paper_scope":
        pipeline.remember_requested_topic(trace["turn_id"], saved["question"], tuple(trace.get("paper_ids", ())))
    pipeline.last_trace = TurnTrace(trace["turn_id"], saved["question"])


def run_dialogue(case, mode, paper_ids, corpus, config, folder, stop, base_evidence):
    path = folder / f'{case["id"]}.json'
    turns = json.loads(path.read_text(encoding="utf-8"))["turns"] if path.is_file() else []
    if len(turns) == len(case["turns"]):
        return turns
    pipeline = build_paper_pipeline(corpus, config, real_pdfs=True, memory_mode=mode)
    for saved in turns:
        restore_turn(pipeline, saved)
    for number, turn in enumerate(case["turns"][len(turns):], len(turns) + 1):
        if stop.is_set():
            break
        scope = tuple(paper_ids[name] for name in turn.get("scope", ()))
        question = turn["question"]
        if outside := turn.get("outside_paper"):
            title = corpus.papers[paper_ids[outside]].source_file.removesuffix(".pdf")
            question = f"请查《{title}》。{question}"
        previous = pipeline.last_trace
        started = monotonic()
        for attempt in range(2):
            answer = pipeline.ask(question, paper_scope=scope)
            trace = pipeline.last_trace
            if trace.status != "model_error":
                break
            if (code := trace.model_status_code) in {401, 402}:
                print(f"{mode}/{case['id']} turn {number}: paused HTTP {code}", flush=True)
                stop.set()
                return turns
            if attempt == 0 and (code in TRANSIENT or trace.error_type in {"APIConnectionError", "APITimeoutError"}):
                pipeline.last_trace = previous
                sleep(2)
                continue
            print(f"{mode}/{case['id']} turn {number}: {trace.error_type} HTTP {code}", flush=True)
        citations = [base_evidence.get(key) or corpus.visual_evidence.get(key) for key in trace.cited_ids]
        citations = [item for item in citations if item is not None]
        checks = score_turn(turn, answer, trace, citations, paper_ids)
        memory = trace.memory_context or {}
        seen_turns = (memory.get("turn_ids", []) + memory.get("recalled_turn_ids", [])
                      + memory.get("unanswered_turn_ids", []))
        turns.append({"question": question, "answer": answer, "checks": checks,
                      "label": turn["group"] if "group" in turn else "short_control",
                      "requires_turn": turn.get("requires_turn"), "trace": asdict(trace),
                      "required_turn_available": turn.get("requires_turn") in seen_turns,
                      "expected": turn, "citations": [asdict(item) for item in citations],
                      "latency_s": round(monotonic() - started, 3)})
        write_json(path, {"id": case["id"], "memory": mode, "turns": turns})
    print(f"{mode}/{case['id']} {len(turns)}/{len(case['turns'])}", flush=True)
    return turns


def all_checks(turn):
    return all(ok for ok in turn["checks"].values() if ok is not None)


def aggregate(turns):
    times = sorted(turn["latency_s"] for turn in turns)
    usage = [item for turn in turns for item in turn["trace"]["model_usage"]]
    counts = {metric: sum(item[metric] or 0 for item in usage) for metric in ("input_tokens", "output_tokens")}
    return {"turns": len(turns), "passed": sum(map(all_checks, turns)),
            "statuses": dict(Counter(turn["trace"]["status"] for turn in turns)),
            "required_turn_available": sum(turn["required_turn_available"] for turn in turns),
            "fact_pass": sum(turn["checks"]["facts"] is True for turn in turns),
            "fact_total": sum(turn["checks"]["facts"] is not None for turn in turns),
            "citation_pass": sum(turn["checks"]["citation_pages"] for turn in turns),
            "scope_pass": sum(turn["checks"]["scope"] for turn in turns),
            "model_calls": len(usage), **counts,
            "calls_with_usage": sum(item["input_tokens"] is not None for item in usage),
            "mean_seconds": round(mean(times), 3) if times else None,
            "p95_seconds": times[ceil(len(times) * 0.95) - 1] if times else None}


def report(output, jobs, manifest):
    results = {}
    for run, mode, case in jobs:
        path = output / run / f'{case["id"]}.json'
        if path.is_file():
            results[(run, case["id"])] = json.loads(path.read_text(encoding="utf-8"))["turns"]
    summary = {"run": manifest, "variants": {}}
    for run in (*MODES, "short_control"):
        all_turns = [turn for (variant, _), turns in results.items() if variant == run for turn in turns]
        grouped = {label: aggregate([turn for turn in all_turns if turn["label"] == label])
                   for label in sorted({turn["label"] for turn in all_turns})}
        summary["variants"][run] = {"overall": aggregate(all_turns), "groups": grouped}
    pairs = {}
    for (mode, case_id), turns in results.items():
        if mode in MODES:
            for number, turn in enumerate(turns, 1):
                if turn["label"] == "older_turn":
                    pairs.setdefault((case_id, number), {})[mode] = all_checks(turn)
    summary["older_turn_pairs"] = [{"id": case_id, "turn": number, **scores}
                                   for (case_id, number), scores in sorted(pairs.items())]
    summary["completed_jobs"] = sum(len(results.get((run, case["id"]), [])) == len(case["turns"])
                                    for run, _, case in jobs)
    summary["planned_jobs"] = len(jobs)
    write_json(output / "summary.json", summary)
    return summary


def run(corpus, config, output, workers=12):
    cases, short = load_cases()
    paper_ids = validate_cases(cases, short, corpus)
    corpus = LockedCorpus(corpus)
    base_evidence = {item.chunk_id: item for item in corpus.chunks}
    plan = {"model": config["model"], "retrieval": corpus.retrieval_mode, "papers": len(corpus.papers),
            "chunks": len(base_evidence), "workers": workers, "long_dialogues": len(cases),
            "turns_per_variant": sum(len(case["turns"]) for case in cases), "short_dialogues": len(short),
            "dataset_sha256": sha256(json.dumps([cases, short], ensure_ascii=False).encode("utf-8")).hexdigest()}
    path = output / "run.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Refusing to mix results from different model, corpus or dataset configurations")
    write_json(path, plan)
    for name in (*MODES, "short_control"):
        (output / name).mkdir(exist_ok=True)
    jobs = [("short_control", "recent", case) for case in short]
    jobs.extend((mode, mode, case) for case in cases for mode in MODES)
    stop = Event()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_dialogue, case, mode, paper_ids, corpus, config,
                               output / run_name, stop, base_evidence) for run_name, mode, case in jobs]
        for future in as_completed(pending):
            future.result()
            report(output, jobs, plan)
    summary = report(output, jobs, plan)
    print(f"RESULT {summary['completed_jobs']}/{summary['planned_jobs']} dialogues saved", flush=True)
