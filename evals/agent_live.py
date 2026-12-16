"""Score real local Agent responses and required MCP trajectory steps."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from evals.retrieval import normalized
from paper_agent import DEFAULT_PAPER_DIR
from paper_qdrant import QdrantConfig
from paper_workbench.__main__ import Workbench
from providers import PROVIDERS


def matches_step(call: dict, step: dict, paper_ids: dict[str, str]) -> bool:
    if call["name"] != step["name"] or call.get("error"):
        return False
    args = call["args"]
    return (("paper" not in step or args.get("paper_id") == paper_ids[step["paper"]])
            and ("page" not in step or args.get("page") == step["page"]))


def required_steps_seen(calls: list[dict], steps: list[dict], paper_ids: dict[str, str]) -> bool:
    matching = iter(calls)
    return all(any(matches_step(call, step, paper_ids) for call in matching) for step in steps)


def score_turn(turn: dict, result: dict, paper_ids: dict[str, str], scope: list[str]) -> dict:
    trace = result["trace"]
    calls = trace["tool_calls"]
    citations = [entry for entry in result["evidence"] if entry["chunk_id"] in trace["cited_ids"]]
    status = turn.get("status", "answered")
    status_ok = trace["status"] in ({"answered", "answered_with_correction"} if status == "answered" else {status})
    checks = {
        "status": status_ok,
        "scope": all(entry["paper_id"] in scope for entry in result["evidence"]) if scope else True,
        "trajectory": required_steps_seen(calls, turn.get("tools", []), paper_ids),
        "mcp": bool(calls) and all(call.get("mcp", {}).get("method") == "tools/call"
                                    and call["origin"] == "model" for call in calls),
    }
    if status == "outside_paper_scope":
        checks["mcp"] = not calls and not trace["model_usage"]
    expected = turn.get("expected", [])
    if expected:
        answer = normalize("NFKC", result["answer"])
        checks["fact"] = all(re.search(item["fact"], answer, re.I | re.S) for item in expected)
        checks["evidence"] = all(any(citation["paper_id"] == paper_ids[item["paper"]]
                                     and citation["page"] in item["pages"]
                                     and normalized(item["anchor"]) in normalized(citation["text"])
                                     for citation in citations) for item in expected)
    else:
        checks["evidence"] = not citations and not trace["cited_ids"]
    return {"status": trace["status"], "answer": result["answer"], "checks": checks,
            "tool_calls": calls, "citation_pages": [(item["source_file"], item["page"]) for item in citations],
            "model_usage": trace["model_usage"], "stop_reason": trace["agent_stop_reason"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("agent_trace_cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ollama-model", default="qwen3:1.7b")
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--qdrant", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.ollama_port <= 65535:
        parser.error("Ollama port must be between 1 and 65535")
    qdrant = QdrantConfig.from_env() if args.qdrant else None
    if args.qdrant and not qdrant:
        parser.error("Set PAPER_QDRANT_URL, PAPER_QDRANT_COLLECTION and PAPER_QDRANT_API_KEY")
    PROVIDERS["ollama"]["base_url"] = f"http://127.0.0.1:{args.ollama_port}"
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    workbench = Workbench(args.paper_dir, offline_only=True, qdrant=qdrant)
    workbench.connect_ollama(args.ollama_model)
    paper_ids = {paper.source_file: paper.paper_id for paper in workbench.corpus.papers.values()}
    results: list[dict] = []
    print(workbench.corpus.retrieval_mode, len(paper_ids), "PDFs", flush=True)
    for case in cases:
        workbench.pipeline.memory.clear()
        workbench.pipeline.last_trace = None
        workbench.turns.clear()
        scope = [paper_ids[name] for name in case.get("scope", [])]
        for index, turn in enumerate(case["turns"], 1):
            started = perf_counter()
            result = workbench.ask(turn["question"], scope)
            if qdrant and workbench.corpus.vector_status != "ready":
                raise RuntimeError("Qdrant degraded during the evaluation")
            scored = score_turn(turn, result, paper_ids, scope)
            row = {"case": case["id"], "turn": index, "question": turn["question"],
                   "seconds": round(perf_counter() - started, 2), **scored}
            results.append(row)
            failed = [name for name, passed in scored["checks"].items() if not passed]
            print(case["id"], index, row["seconds"], f"FAIL {', '.join(failed)}" if failed else "PASS", flush=True)
    totals = Counter(key for row in results for key in row["checks"])
    passes = Counter(key for row in results for key, passed in row["checks"].items() if passed)
    metrics = {key: {"passed": passes[key], "total": total} for key, total in totals.items()}
    completed = sum(all(row["checks"].values()) for row in results)
    report = {"model": args.ollama_model, "retrieval": workbench.corpus.retrieval_mode,
              "passed": completed, "total": len(results), "metrics": metrics, "turns": results}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Complete turns {completed}/{len(results)}", json.dumps(metrics), flush=True)
    raise SystemExit(0 if completed == len(results) else 1)


if __name__ == "__main__":
    main()
