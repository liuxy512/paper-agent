import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from paper_agent import Evidence, GroundedTurn, PaperRef, SessionMemory, build_paper_pipeline
from paper_tools import MAX_TOOL_CALLS
from providers import AssistantTurn


class HarnessTests(TestCase):
    def setUp(self):
        self.a = Evidence("a-03", "a", "论文 1", 3, "论文 1 使用知识蒸馏。")
        self.b = Evidence("b-02", "b", "论文 2", 2, "论文 2 使用动态温度知识蒸馏。")
        self.calls = []
        corpus = SimpleNamespace(
            papers={"a": self.a, "b": self.b}, chunks=(self.a, self.b), retrieval_mode="fixture",
            search_papers=lambda question: ("b",) if "论文 2" in question else (),
            rank_chunks=self.rank_chunks,
        )
        self.pipeline = build_paper_pipeline(corpus, {"model": "deepseek-flash"}, real_pdfs=True, model_tools=False)

    def rank_chunks(self, query, scope, english_query):
        self.calls.append((query, scope, english_query))
        items = (self.a, self.b) if query != "first search" else ()
        return [SimpleNamespace(evidence=item, bm25_rank=1, dense_rank=None, rrf_rank=1,
                                cross_encoder_rank=None, rerank_rank=None, rerank_score=None)
                for item in items if not scope or item.paper_id in scope]

    def model(self, replies):
        def stream(model, system, messages, tools, options):
            self.assertEqual(tools, [])
            yield AssistantTurn(json.dumps(next(replies), ensure_ascii=False), [], 0, 0)
        return stream

    def test_explicit_followup_controls_scope_and_updates_memory(self):
        self.pipeline.memory.turns.append(GroundedTurn(
            1, "论文 1 怎么做知识蒸馏？", "使用知识蒸馏。", (PaperRef("a", "论文 1"),),
        ))
        stream = self.model(iter([
            {"intent": "follow_up", "query": "论文 2 的知识蒸馏", "english_query": "knowledge distillation",
             "paper_ids": ["a", "invented"]},
            {"answer": "使用动态温度 [b-02]", "citation_ids": ["b-02"]},
        ]))
        with patch("paper_harness.stream", stream), patch("providers.stream", stream):
            answer = self.pipeline.ask("论文 2 呢？")
        self.assertIn("动态温度", answer)
        self.assertEqual(self.calls, [("论文 2 的知识蒸馏", ("b",), "knowledge distillation")])
        trace = self.pipeline.last_trace
        self.assertEqual(trace.query_plan["scope_source"], "explicit_question")
        self.assertEqual(trace.tool_calls[0]["origin"], "harness")
        self.assertEqual([step.name for step in trace.stages],
                         ["search_papers", "plan_query", "validate_query_plan", "retrieve_chunks",
                          "assess_evidence", "validate_citations", "update_memory"])
        self.assertEqual(self.pipeline.memory.turns[-1].papers[0].paper_id, "b")

    def test_blocked_paper_does_not_reach_model_or_retrieval(self):
        with patch("paper_harness.stream", side_effect=AssertionError("unexpected request")):
            self.pipeline.ask("论文 2 呢？", paper_scope=("a",))
        self.assertEqual(self.pipeline.last_trace.status, "outside_paper_scope")
        self.assertEqual(self.calls, [])

    def test_failed_named_topic_recovers_after_intervening_turns(self):
        pipeline = build_paper_pipeline(self.pipeline.corpus, {"model": "deepseek-flash"},
                                        real_pdfs=True, memory_mode="compact", model_tools=False)
        first = "论文 2 的轮对轴承案例用多高的采样频率？"
        stream = self.model(iter([
            {"intent": "lookup", "query": first, "paper_ids": ["a"]},
            {"answer": None, "citation_ids": [], "missing_evidence": "缺少采样频率"},
        ]))
        with patch("paper_harness.stream", stream), patch("providers.stream", stream):
            pipeline.ask(first)
        self.assertEqual(pipeline.last_trace.status, "insufficient_evidence")
        self.assertFalse(pipeline.memory.turns)

        for number in range(2, 12):
            unrelated = GroundedTurn(number, "论文 1 怎么做蒸馏？", "使用蒸馏。", (PaperRef("a", "论文 1"),))
            pipeline.memory.remember(unrelated, unrelated.question, (self.a,))
        pipeline.last_trace.turn_id = 11

        question = "翻回开头聊的轮对轴承案例，实验用了哪些车速？"
        context = pipeline.memory.context(question, (), ("a",), turn_id=12)
        self.assertFalse(context.unanswered_topics)
        stream = self.model(iter([
            {"intent": "follow_up", "query": "论文 1 的案例车速", "english_query": "wrong study", "paper_ids": ["a"]},
            {"answer": "这轮找到论文 2 的原文 [b-02]", "citation_ids": ["b-02"]},
        ]))
        with patch("paper_harness.stream", stream), patch("providers.stream", stream):
            self.assertIn("[b-02]", pipeline.ask(question))
        self.assertEqual(pipeline.last_trace.memory_context["unanswered_turn_ids"], [1])
        self.assertEqual(pipeline.last_trace.query_plan["scope_source"], "unanswered_topic")
        self.assertEqual(self.calls[-1], (f"{first} {question}", ("b",), ""))
        self.assertEqual(pipeline.memory.turns[-1].papers[0].paper_id, "b")

    def test_harness_retries_once_inside_selection(self):
        stream = self.model(iter([
            {"intent": "lookup", "query": "first search", "paper_ids": ["a", "unknown"]},
            {"answer": None, "citation_ids": [], "next_query": "distillation temperature", "reason": "缺少温度"},
            {"answer": "使用动态温度 [b-02]", "citation_ids": ["b-02"]},
        ]))
        with patch("paper_harness.stream", stream), patch("providers.stream", stream):
            answer = self.pipeline.ask("蒸馏温度怎么设？", paper_scope=("b",))
        self.assertIn("动态温度", answer)
        self.assertEqual(self.calls, [("first search", ("b",), ""), ("distillation temperature", ("b",), "")])
        trace = self.pipeline.last_trace
        self.assertEqual(trace.retry_status, "new_evidence")
        self.assertEqual([call["origin"] for call in trace.tool_calls], ["harness", "harness_retry"])

    def test_comparison_searches_each_paper_and_keeps_supported_result(self):
        stream = self.model(iter([
            {"intent": "compare", "query": "知识蒸馏比较", "paper_ids": ["a", "b"]},
            {"papers": [
                {"paper_id": "a", "answer": "使用知识蒸馏", "citation_ids": ["a-03"]},
                {"paper_id": "b", "answer": None, "citation_ids": [],
                 "missing_evidence": "缺少该设置", "english_query": "specific setting"},
            ]},
        ]))
        with patch("paper_harness.stream", stream), patch("paper_tools.stream", stream):
            answer = self.pipeline.ask("比较两篇的知识蒸馏", paper_scope=("a", "b"))
        self.assertIn("使用知识蒸馏", answer)
        self.assertIn("缺少该设置", answer)
        self.assertEqual(self.calls, [("知识蒸馏比较", ("a",), ""), ("知识蒸馏比较", ("b",), ""),
                                      ("知识蒸馏比较", ("b",), "specific setting")])
        trace = self.pipeline.last_trace
        self.assertEqual(trace.status, "answered_with_gaps")
        self.assertEqual([item["supplemented"] for item in trace.evidence_coverage], [False, True])

    def test_default_deepseek_agent_finalizes_from_evidence_when_tool_budget_runs_out(self):
        calls = [{"id": str(number), "name": "retrieve_chunks",
                  "input": {"query": f"search {number}", "paper_ids": ["b"]}}
                 for number in range(MAX_TOOL_CALLS + 1)]
        pipeline = build_paper_pipeline(self.pipeline.corpus, {"model": "deepseek-flash"}, real_pdfs=True)
        final = self.model(iter([{"answer": "Supported result [b-02]", "citation_ids": ["b-02"]}]))
        with patch("paper_tools.stream", return_value=iter([AssistantTurn("", calls, 0, 0)])) as model, \
                patch("providers.stream", final):
            self.assertIn("[b-02]", pipeline.ask("Find supporting evidence", paper_scope=("b",)))
        self.assertTrue(model.call_args.args[3])
        self.assertEqual(len(self.calls), MAX_TOOL_CALLS)
        self.assertEqual(pipeline.last_trace.agent_stop_reason, "tool_call_limit")
        self.assertEqual([call["model_turn"] for call in pipeline.last_trace.tool_calls], [1] * MAX_TOOL_CALLS)


class LongDialogueMemoryTests(TestCase):
    def test_compacts_evicted_turn_and_keeps_recall_inside_scope(self):
        sessions = {mode: SessionMemory(mode) for mode in ("recent", "full", "compact")}
        first = PaperRef("a", "论文 A")
        second = PaperRef("b", "论文 B")
        item = Evidence("a-03", "a", "论文 A", 3, "Original evidence")
        for turn_number in range(1, 9):
            paper = first if turn_number == 1 else second
            question = "336 步转炉煤气模型的 MSE？" if turn_number == 1 else "机械寿命采样"
            turn = GroundedTurn(turn_number, question, "前一轮回答", (paper,))
            for memory in sessions.values():
                memory.remember(turn, question, (item,) if turn_number == 1 else ())
        followup = "回到第一轮，MAE 呢？"
        self.assertEqual([turn.turn_id for turn in sessions["recent"].context(followup, ()).recent_turns],
                         list(range(3, 9)))
        self.assertEqual(sessions["full"].context(followup, ()).recent_turns[0].turn_id, 1)
        compact = sessions["compact"]
        recalled, = compact.context(followup, ()).recalled_anchors
        self.assertEqual((recalled.turn_id, recalled.evidence[0].page), (1, 3))
        self.assertNotIn("前一轮回答", json.dumps(compact.context(followup, ()).payload()["recalled_anchors"],
                                              ensure_ascii=False))
        self.assertEqual(compact.context(followup, (), ("b",)).recalled_anchors, ())
        natural, = compact.context("回到转炉煤气模型，MAE 呢？", ()).recalled_anchors
        self.assertEqual(natural.turn_id, 1)
        compact.clear()
        self.assertEqual(compact.context(followup, ()).recalled_anchors, ())
        self.assertEqual(compact.context(followup, ()).recent_turns, ())
