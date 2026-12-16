from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from paper_agent import Evidence
from paper_workbench import comparison
from paper_workbench.comparison_evidence import check_result, comparison_verdict, requested_conditions
from providers import AssistantTurn


class ComparisonTests(TestCase):
    def setUp(self):
        self.tep = Evidence("a-7", "a", "TEP paper", 7,
                            "In session 5 of the imbalanced TEP experiment the accuracy was 72.25%.")
        self.other = Evidence("b-10", "b", "Gear paper", 10,
                              "The gear test rig achieved an accuracy of 98.61%.")
        self.extra = Evidence("b-16", "b", "Gear paper", 16,
                              "Case 2 used a high-speed wheelset bearing test rig.")
        self.required = {"dataset": "TEP", "setting": "imbalanced", "stage": "5", "metric": "accuracy"}

    def measurement(self, item, value, **conditions):
        return {"conditions": conditions, "value": value, "description": "论文报告的结果",
                "quotes": [{"chunk_id": item.chunk_id, "quote": item.text}]}

    def test_conditions_and_exact_value(self):
        raw = self.measurement(self.tep, "72.25%", dataset="TEP", setting="类别不均衡",
                               stage="Session 5", metric="准确率")
        evidence = {self.tep.chunk_id: self.tep}
        record, _ = check_result(raw, self.required, evidence, True)
        self.assertEqual(record["value"], "72.25%")
        self.assertIsNone(check_result({**raw, "value": "2.25%"}, self.required, evidence, True)[0])
        self.assertIsNone(check_result({**raw, "quotes": [{"chunk_id": self.tep.chunk_id,
                                                           "quote": "different original quote"}]},
                                       self.required, evidence, True)[0])

    def test_unmatched_result_retries_and_stays_empty(self):
        corpus = SimpleNamespace(papers={
            key: SimpleNamespace(title=item.title, source_file=None)
            for key, item in (("a", self.tep), ("b", self.other))
        })

        def rank_chunks(query, scope, english):
            item = self.tep if scope == ("a",) else self.other
            matches = [item, self.extra] if "targeted" in english else [item]
            return [SimpleNamespace(evidence=entry) for entry in matches]

        corpus.rank_chunks = rank_chunks
        corpus.read_visuals = lambda paper_id, page: ()

        def model_json(config, system, payload):
            if system == comparison.PLAN_PROMPT:
                return {"conditions": self.required, "require_number": True}
            if system == comparison.VERIFY_PROMPT:
                return {"supported": [0]}
            source = self.tep if payload["paper"] == self.tep.title else self.other
            value = "72.25%" if source is self.tep else "98.61%"
            conditions = self.required if source is self.tep else {"dataset": "gear rig", "metric": "accuracy"}
            if system == comparison.RESULT_PROMPT:
                return {"measurements": [self.measurement(source, value, **conditions)],
                        "retry_query": "targeted"}
            return {field: {"text": "已提取", "citation_ids": [source.chunk_id]} for field in payload["fields"]}

        with patch.object(comparison, "model_json", side_effect=model_json):
            report = comparison.compare_papers(corpus, {}, ("a", "b"), "TEP 第5阶段准确率")
        self.assertIn("72.25%", report["rows"][0]["cells"]["results"]["text"])
        rejected = report["rows"][1]["cells"]["results"]
        self.assertEqual(rejected["text"], "")
        self.assertIn("TEP", rejected["missing"])
        trace = report["trace"]["papers"][1]
        self.assertEqual(trace["searches"][-1]["candidates"][-1]["page"], 16)
        self.assertEqual(trace["searches"][-1]["phase"], "retry")
        self.assertEqual(trace["selected"]["results"], [])
        export = comparison.export_markdown(report).decode("utf-8")
        self.assertIn("## 评审待办", export)
        self.assertIn("Gear paper · 主要结果。补充原始记录或安排验证", export)

    def test_ollama_comparison_ignores_unrequested_numeric_conditions(self):
        corpus = SimpleNamespace(
            papers={"a": self.tep, "b": self.other},
            rank_chunks=lambda _, scope, __: (SimpleNamespace(evidence=self.tep if scope == ("a",) else self.other),),
        )

        def model(config, system, payload):
            if system == comparison.PLAN_PROMPT:
                return {"conditions": {"dataset": "dataset", "stage": "incremental_stage", "metric": "accuracy"},
                        "compare_results": True, "require_number": True}
            self.assertEqual(system, comparison.ASSESS_PROMPT)
            self.assertEqual(payload["required_conditions"], {})
            return {key: {"text": "原文摘要", "citation_ids": [payload["evidence"][0]["chunk_id"]]}
                    for key in payload["fields"]}

        with patch.object(comparison, "model_json", side_effect=model):
            report = comparison.compare_papers(corpus, {"model": "ollama/qwen3:1.7b"}, ("a", "b"),
                                               "两篇论文如何保留旧知识？", mode="rag")
        self.assertIsNone(report["verdict"])
        self.assertTrue(all(row["cells"]["method"]["sources"] for row in report["rows"]))

    def test_different_aggregation_is_not_directly_comparable(self):
        profiles = [{"dataset": "CWRU", "metric": "accuracy", "aggregation": "single test set"},
                    {"dataset": "CWRU", "metric": "平均准确率", "aggregation": "cross-task mean"}]
        rows = [{"cells": {"results": {"measurements": [{"conditions": profile}]}}} for profile in profiles]
        verdict = comparison_verdict(rows)
        self.assertEqual(verdict["status"], "different_conditions")
        self.assertIn("统计口径", verdict["text"])
        self.assertNotIn("指标分别为", verdict["text"])

    def test_mean_accuracy_matches_required_metric_and_keeps_aggregation(self):
        evidence = {self.tep.chunk_id: self.tep}
        result = self.measurement(self.tep, "72.25%", metric="平均准确率", aggregation="12 个迁移任务平均")
        self.assertEqual(check_result(result, {"metric": "accuracy"}, evidence, True)[0]["conditions"]["aggregation"],
                         "12 个迁移任务平均")
        del result["conditions"]["aggregation"]
        self.assertEqual(check_result(result, {"metric": "accuracy"}, evidence, True)[0]["conditions"]["aggregation"],
                         "平均")
        self.assertIsNone(check_result({**result, "conditions": {"metric": "balanced accuracy"}},
                                       {"metric": "accuracy"}, evidence, True)[0])

    def test_missing_result_keeps_model_details_out_of_table(self):
        row = {"measurements": [], "missing": "未找到抗噪实验，常规分类准确率为 99.38%。"}
        cell, reasons = comparison.validated_results({}, "抗噪实验", row, {}, {"setting": "不同信噪比"}, False)
        self.assertEqual(cell["text"], "")
        self.assertEqual(cell["missing"], "未找到匹配结果（实验设置 不同信噪比）。")
        self.assertIn("99.38%", reasons[0])

    def test_forecast_horizon_corrects_mislabeled_stage(self):
        focus = "只填完整模型 336 步预测的 MSE。"
        required = requested_conditions(focus, {"stage": "336", "metric": "MSE"})
        self.assertEqual(required, {"horizon": "336", "experiment": "main", "metric": "MSE"})
        item = Evidence("p-c1", "p", "Forecasting", 6, "Table 2 Main results. FA-iTransformer MSE 336 steps: 0.415")
        result = self.measurement(item, "0.415", horizon="336-step", metric="MSE", experiment="main")
        self.assertIsNotNone(check_result(result, required, {item.chunk_id: item}, True)[0])
        self.assertIsNone(check_result(result, {**required, "horizon": "192"}, {item.chunk_id: item}, True)[0])

    def test_ablation_caption_can_disqualify_a_value_in_a_continuation_chunk(self):
        header = Evidence("pdf-example-p9-c1", "p", "SCLIFD", 9, "TABLE IV ABLATION RESULTS ON TEP AND MFF")
        item = Evidence("pdf-example-p9-c2", "p", "SCLIFD", 9, "Mixed 100.00% 89.70% 97.94%")
        result = self.measurement(item, "89.70%", experiment="main")
        evidence = {item.chunk_id: item, header.chunk_id: header}
        accepted, issue = check_result(result, {"experiment": "main"}, evidence, True)
        self.assertIsNone(accepted)
        self.assertIn("消融", issue)

    def test_explicit_target_value_beats_selected_one_off_experiment(self):
        source = Evidence("a-7", "a", "CWRU", 7, "One noisy test gave 99.5%. Ten-run mean was 99.4%.")
        candidates = [self.measurement(source, "99.5%", aggregation="single run"),
                      self.measurement(source, "99.4%", aggregation="ten-run mean")]
        with patch.object(comparison, "model_json", return_value={"supported": [0, 1], "selected": 0}):
            cell, _ = comparison.validated_results(
                {}, "比较 99.38% 和 99.4% 的统计口径", {"measurements": candidates}, {source.chunk_id: source}, {}, True,
            )
        self.assertEqual(cell["comparison_index"], 1)

    def test_retry_uses_remaining_budget_and_records_token_usage(self):
        class TemporaryError(Exception):
            status_code = 503

        def model(*args):
            if len(options) == 1:
                raise TemporaryError()
            yield AssistantTurn("{}", [], 12, 3)

        options = []

        def stream(*args):
            options.append(args[-1])
            return model()

        run = comparison.ComparisonRun(comparison.monotonic() + 10)
        with patch.object(comparison, "stream", stream), patch.object(comparison, "sleep"):
            self.assertEqual(comparison.model_json({"model": "deepseek-flash", "_comparison_run": run},
                                                   comparison.PLAN_PROMPT, {}), {})
        self.assertEqual([event["attempt"] for event in run.events], [1, 2])
        self.assertEqual(run.events[0]["error"], "TemporaryError")
        self.assertEqual(run.events[1]["input_tokens"], 12)
        self.assertLessEqual(options[-1]["_paper_request_timeout"], 10)

    def test_partial_failure_preserves_completed_rows_and_distinguishes_gaps(self):
        corpus = SimpleNamespace(
            papers={"a": self.tep, "b": self.other},
            rank_chunks=lambda _, scope, __: (SimpleNamespace(evidence=self.tep),) if scope == ("a",) else (),
            read_visuals=lambda *_: (),
        )

        def model(config, system, payload):
            if system == comparison.PLAN_PROMPT:
                return {}
            if config["_comparison_paper"] == "b":
                raise comparison.ComparisonTimeout()
            return {"results": {"text": "72.25%", "citation_ids": [self.tep.chunk_id]}}

        with patch.object(comparison, "model_json", side_effect=model):
            report = comparison.compare_papers(corpus, {}, ("a", "b"), "问题", mode="rag")
        self.assertEqual(report["rows"][0]["cells"]["results"]["text"], "72.25%")
        self.assertEqual(report["rows"][1]["cells"]["results"]["status"], "error")
        self.assertIn("处理失败", comparison.export_markdown(report).decode("utf-8"))
