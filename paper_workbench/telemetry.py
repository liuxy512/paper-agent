"""Content-free request and Agent summaries for the service log."""

import json
import logging
from datetime import datetime, timezone


logger = logging.getLogger("paper_workbench.requests")


def configure_logging() -> None:
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())


def write_request(event: dict) -> None:
    logger.info(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                            "event": "http_request", **event}, separators=(",", ":")))


def ask_summary(trace: dict) -> dict:
    return {
        "outcome": trace["status"],
        "turn_id": trace["turn_id"],
        "evidence_count": len(trace["retrieved_ids"]),
        "citation_count": len(trace["cited_ids"]),
        "tool_calls": len(trace["tool_calls"]),
        "agent_stop_reason": trace["agent_stop_reason"],
        "stages": [{"name": stage["name"], "elapsed_ms": stage["elapsed_ms"]} for stage in trace["stages"]],
        "usage_records": len(trace["model_usage"]),
        "input_tokens": token_total(trace["model_usage"], "input_tokens"),
        "output_tokens": token_total(trace["model_usage"], "output_tokens"),
        "model_status_code": trace["model_status_code"],
    }


def token_total(records: list[dict], field: str) -> int | None:
    counts = [item[field] for item in records if item[field] is not None]
    return sum(counts) if counts else None


def comparison_summary(report: dict) -> dict:
    trace = report["trace"]
    errors = sum(row.get("status") == "error" for row in report["rows"])
    gaps = sum(not cell["text"] for row in report["rows"] for cell in row["cells"].values())
    if errors == len(report["rows"]):
        outcome = "failed"
    elif errors or gaps or trace["plan_error"]:
        outcome = "partial"
    else:
        outcome = "completed"
    return {
        "outcome": outcome, "report_id": report["id"], "paper_count": len(report["rows"]),
        "failed_papers": errors, "empty_cells": gaps,
        "stages": [{"name": event["step"], "elapsed_ms": round(event["elapsed_seconds"] * 1000, 3),
                    "failed": "error" in event} for event in trace["events"]],
        **trace["usage"],
    }
