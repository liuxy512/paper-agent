"""Run the offline release checks against the annotated reference corpus."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from evals.rd_dataset import build
from paper_agent import DEFAULT_PAPER_DIR

REFERENCE_SCOPES = ("known-paper", "corpus")


def run(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-X", "utf8", "-m", module, *args], check=True)


def read_report(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--output", required=True, type=Path, help="目录，用于保存逐题评测报告")
    parser.add_argument("--baseline-dir", type=Path, help="包含上次参考论文评测报告的本地目录")
    args = parser.parse_args()
    baseline_scores = {}
    baseline_pages = None
    if args.baseline_dir is not None:
        if args.baseline_dir.resolve() == args.output.resolve():
            parser.error("基线目录与输出目录必须不同")
        try:
            baseline_scopes = read_report(args.baseline_dir / "retrieval.json")["scopes"]
            baseline_rows = read_report(args.baseline_dir / "comparison-retrieval.json")
            if len(baseline_rows) != 102 or any(baseline_scopes[scope]["count"] != 100 for scope in REFERENCE_SCOPES):
                parser.error("基线报告与当前参考题集的规模不匹配")
            baseline_pages = sum(row["page_hit"] for row in baseline_rows)
            baseline_scores = {scope: (baseline_scopes[scope]["hit_count"], baseline_scopes[scope]["mrr_at_5"])
                               for scope in REFERENCE_SCOPES}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"无法读取基线报告：{exc}")
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = ("--paper-dir", str(args.paper_dir))
    retrieval_report = args.output / "retrieval.json"
    comparison_report = args.output / "comparison-retrieval.json"
    rd_report = args.output / "rd-retrieval.json"

    try:
        run("unittest", "tests.test_paper_harness", "tests.test_paper_comparison", "tests.test_paper_workbench",
            "tests.test_paper_qdrant")
        run("evals.boundaries", *corpus, "--output", str(args.output / "boundaries.json"))
        run("evals.retrieval", *corpus, "--set", "all", "--scope", "both", "--mode", "bm25",
            "--output", str(retrieval_report))
        run("evals.comparison_retrieval", *corpus, "--output", str(comparison_report))
        with TemporaryDirectory(prefix="rd-eval-", dir=args.output.resolve()) as directory:
            dataset = Path(directory)
            build(dataset)
            run("evals.retrieval", "--paper-dir", str(dataset / "pdfs"), "--cases-file", str(dataset / "cases.json"),
                "--mode", "bm25", "--scope", "both", "--quiet", "--output", str(rd_report))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"发布检查失败，{exc.cmd[4]} 退出码为 {exc.returncode}。") from None

    failures = []
    scopes = read_report(retrieval_report)["scopes"]
    for scope in REFERENCE_SCOPES:
        result = scopes[scope]
        if result["count"] != 100:
            failures.append(f"{scope} 的参考题数量应为 100")
        if scope in baseline_scores:
            hits, mrr = baseline_scores[scope]
            if result["hit_count"] < hits or result["mrr_at_5"] < mrr:
                failures.append(f"{scope} 的 Hit@5 或 MRR@5 低于本地基线")
    rows = read_report(comparison_report)
    if len(rows) != 102:
        failures.append("对比检索应输出 102 个论文行")
    if baseline_pages is not None and sum(row["page_hit"] for row in rows) < baseline_pages:
        failures.append("对比检索的页码命中数低于本地基线")
    rd_scopes = read_report(rd_report)["scopes"]
    for scope, result in rd_scopes.items():
        if result["count"] != 144 or result["hit_count"] / result["count"] < 0.95:
            failures.append(f"合成研发题集 {scope} 的 144 题门槛为 Hit@5 ≥ 95%")
    if failures:
        raise SystemExit("发布检查失败\n" + "\n".join(failures))
    print(f"发布检查通过，逐题报告位于 {args.output.resolve()}")


if __name__ == "__main__":
    main()
