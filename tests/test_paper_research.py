"""Deterministic regressions for research planning, state, and budget guards."""
import json
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
import unittest
from unittest.mock import patch
from urllib.request import Request

from mcp.types import MCPServerConfig
from paper_agent import ConversationContext, Draft, Evidence, TurnTrace, generate_with_model
from paper_research import (
    RESEARCH_MODEL, ResearchBudget, ResearchError, ResearchLimits, ResearchManager, ResearchStep, ResearchStop,
    ResearchTask, attach_table_unit, execute_research, parse_research_plan, plan_research,
)
from paper_tools import record_tool
from paper_workbench.__main__ import Workbench, WorkbenchServer
from providers import AssistantTurn

PAPER = "pdf-aaaaaaaaaaaa"
EVIDENCE = Evidence(PAPER + "-p1-c1", PAPER, "Bearing", 1, "Task 0 speed: 30 km/h", source_file="bearing.pdf")
CONFIG = {"model": RESEARCH_MODEL}


class Corpus:
    papers = {PAPER: EVIDENCE}
    vision_model = None

    def scope_is_current(self, scope):
        return scope == (PAPER,)

    def search_papers(self, question):
        return (PAPER,)


class PlanAndStateTests(unittest.TestCase):
    def test_plan_accepts_ordered_dependencies_rejects_invalid_scope_and_cycle(self):
        first = {"question": "read", "paper_id": PAPER, "depends_on": []}
        second = {"question": "compare", "paper_id": PAPER, "depends_on": [1]}
        valid = parse_research_plan({"steps": [first, second]}, (PAPER,))
        self.assertEqual(valid[1].depends_on, (1,))
        for plan in ({"steps": [{**first, "depends_on": [1]}]},
                     {"steps": [{**first, "paper_id": "outside"}]},
                     {"steps": [first, first]},
                     {"steps": [{**first, "depends_on": [True]}]}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                parse_research_plan(plan, (PAPER,))

    def test_bad_planner_output_falls_back_to_original_question(self):
        with patch("paper_research.stream", return_value=iter([AssistantTurn("{invalid", [], 0, 0)])):
            plan, kind, issue = plan_research(CONFIG, "wheelset speed", Corpus(), (PAPER,))
        self.assertEqual(plan, [ResearchStep(1, "wheelset speed")])
        self.assertEqual((kind, issue), ("fallback", "invalid_model_plan"))

    def test_gap_replans_once_and_unlocks_dependency(self):
        task = ResearchTask("wheelset", (PAPER,), ResearchBudget(ResearchLimits(), Lock()))
        plan = [ResearchStep(1, "Get speed"), ResearchStep(2, "Use first step", depends_on=(1,))]
        calls = []

        def agent(config, corpus, trace, context):
            calls.append((trace.query, [turn.turn_id for turn in context.recent_turns]))
            if len(calls) == 1:
                return Draft(None, missing_evidence="initial search missed"), ()
            return Draft(f"30 km/h [{EVIDENCE.chunk_id}]", (EVIDENCE.chunk_id,)), (EVIDENCE,)

        with patch("paper_research.plan_research", return_value=(plan, "model", None)), patch(
                "paper_research.run_tool_agent", side_effect=agent):
            execute_research(task, Corpus(), CONFIG)
        result = task.snapshot()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([ev["retry_of"] for ev in result["events"] if ev["event"] == "replan"], [1])
        self.assertEqual(calls[-1][1], [1])
        self.assertEqual(result["steps"][-1]["id"], 3)
        self.assertEqual(result["steps"][-1]["retry_of"], 1)

    def test_missing_dependency_and_forged_citation_never_complete(self):
        task = ResearchTask("wheelset", (PAPER,), ResearchBudget(ResearchLimits(), Lock()))
        plan = [ResearchStep(1, "Get speed"), ResearchStep(2, "Use first step", depends_on=(1,))]
        bad = Draft("fabricated [fabricated-id]", ("fabricated-id",))
        with patch("paper_research.plan_research", return_value=(plan, "model", None)), patch(
                "paper_research.run_tool_agent", return_value=(bad, (EVIDENCE,))) as agent:
            execute_research(task, Corpus(), CONFIG)
        self.assertEqual(task.snapshot()["status"], "failed")
        steps = task.snapshot()["steps"]
        self.assertEqual(steps[0]["reason"], "citation_not_retrieved_this_turn")
        self.assertEqual(steps[1]["reason"], "dependency_not_completed")
        self.assertEqual(agent.call_count, 2)
        self.assertFalse(any("answer" in row for row in steps))

    def test_measurement_row_label_is_not_accepted_as_a_value(self):
        question = "Read page 1 and report the Task 0 wheelset speed"
        task = ResearchTask(question, (PAPER,), ResearchBudget(ResearchLimits(), Lock()))
        plan = [ResearchStep(1, question)]
        label = Draft(f"Task 0 wheelset speed [{EVIDENCE.chunk_id}]", (EVIDENCE.chunk_id,))
        value = Draft(f"30 km/h [{EVIDENCE.chunk_id}]", (EVIDENCE.chunk_id,))
        with patch("paper_research.plan_research", return_value=(plan, "model", None)), patch(
                "paper_research.run_tool_agent", side_effect=[(label, (EVIDENCE,)), (value, (EVIDENCE,))]):
            execute_research(task, Corpus(), CONFIG)
        result = task.snapshot()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["steps"][0]["reason"], "missing_measurement_value")
        self.assertEqual(result["steps"][1]["answer"], value.answer)

    def test_table_unit_requires_a_matching_row_and_unique_printed_unit(self):
        table = Evidence(EVIDENCE.chunk_id, PAPER, "Bearing", 1,
                         "PDF table\nDataset | wheel set speeds(Km/h) | Fault\nA | 30 (Task 0) | OF",
                         kind="native_table")
        other = Evidence(PAPER + "-p1-c2", PAPER, "Bearing", 1,
                         "PDF table\nDataset | wheel set speeds(m/s) | Fault\nA | 30 (Task 0) | OF",
                         kind="native_table")
        raw = f"30 (Task 0) [{table.chunk_id}]"
        self.assertEqual(attach_table_unit(raw, "Report Task 0 wheelset speed", (table,)),
                         f"30 Km/h (Task 0) [{table.chunk_id}]")
        self.assertEqual(attach_table_unit(raw, "Report Task 1 wheelset speed", (table,)), raw)
        self.assertEqual(attach_table_unit(raw, "Report Task 0 wheelset speed", (table, other)), raw)

    def test_malformed_research_answer_becomes_evidence_gap(self):
        context = ConversationContext((), (PAPER,), (), ())
        config = {**CONFIG, "_paper_research_budget": object(), "_paper_history_questions_only": True}
        with patch("providers.stream", return_value=iter([AssistantTurn('{"answer":"","citation_ids":[]}', [], 0, 0)])) as mock:
            draft = generate_with_model(config, "What was the Task 0 speed?", (EVIDENCE,), context, "final")
        self.assertIsNone(draft.answer)
        self.assertTrue(draft.missing_evidence)
        self.assertEqual(set(mock.call_args.args[-1]["_paper_ollama_schema"]["properties"]), {"answer", "citation_ids"})

    def test_limits_and_one_worker(self):
        manager = ResearchManager(Lock())
        held = Event()
        self.addCleanup(held.set)
        with patch("paper_research.execute_research", side_effect=lambda *_: held.wait(2)):
            first = manager.create("one", (PAPER,), ResearchLimits(), Corpus(), CONFIG)
            with self.assertRaises(ResearchError) as duplicate:
                manager.create("two", (PAPER,), ResearchLimits(), Corpus(), CONFIG)
            self.assertEqual(duplicate.exception.status, 409)
            self.assertEqual(len(manager.list()), 1)
            self.assertEqual(manager.get(first["id"]).snapshot()["status"], "queued")
        with self.assertRaises(ResearchError):
            ResearchLimits.parse({"model_calls": True})
        with self.assertRaises(ResearchError):
            manager.create("third", (PAPER,), ResearchLimits(), Corpus(), {"model": "openai/gpt"})

    def test_budget_charges_dispatched_tools_across_steps(self):
        class Client:
            config = MCPServerConfig(name="paper-library")
            count = 0

            def call_paper_tool(self, name, args):
                self.count += 1
                return {"papers": []}, ()

        budget = ResearchBudget(ResearchLimits(tool_calls=1), Lock())
        client = Client()
        record_tool(TurnTrace(1, "one"), Corpus(), {}, "search_papers", {"query": "bearing"},
                    mcp_client=client, budget=budget)
        with self.assertRaises(ResearchStop) as stopped:
            record_tool(TurnTrace(2, "two"), Corpus(), {}, "search_papers", {"query": "load"},
                        mcp_client=client, budget=budget)
        self.assertEqual(stopped.exception.reason, "tool_call_limit")
        self.assertEqual(client.count, 1)
        self.assertEqual(budget.tool_calls, 1)


class TransportAndApiTests(unittest.TestCase):
    def start_http(self, server):
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def test_deadline_interrupts_an_open_response_and_releases_model_lock(self):
        request_arrived = Event()
        release_server = Event()

        class SlowLocalServer(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                request_arrived.set()
                release_server.wait(4)

        # start_http shuts down the serving thread before closing the socket.
        server = ThreadingHTTPServer(("127.0.0.1", 0), SlowLocalServer)
        self.start_http(server)
        budget = ResearchBudget(ResearchLimits(seconds=1), Lock())
        url = f"http://127.0.0.1:{server.server_port}/api/chat"
        started = monotonic()
        try:
            with self.assertRaises(ResearchStop) as stopped:
                with budget.open_model_response(Request(url, data=b"{}")):
                    self.fail("unexpected test HTTP response")
            self.assertTrue(request_arrived.is_set())
            self.assertEqual(stopped.exception.reason, "time_limit")
            self.assertLess(monotonic() - started, 2.5)
            self.assertFalse(budget.model_lock.locked())
        finally:
            release_server.set()

    def test_create_poll_and_cancel_use_existing_origin_guard(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        bench = Workbench(Path(folder.name), offline_only=True)
        bench.corpus = Corpus()
        bench.config = CONFIG
        server = WorkbenchServer(0, bench)
        self.start_http(server)

        def post(path, data, origin):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request("POST", path, body=json.dumps(data),
                             headers={"Origin": origin, "Content-Type": "application/json"})
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        self.assertEqual(post("/api/research/tasks", {"question": "speed"}, "https://wrong.invalid")[0], 403)
        released = Event()
        self.addCleanup(released.set)

        def work(task, *_):
            task.transition("planning")
            task.budget.cancel_event.wait(2)
            task.transition("cancelled", "cancel_requested")
            released.set()

        with patch("paper_research.execute_research", side_effect=work):
            status, init = post("/api/research/tasks", {"question": "speed", "paper_ids": [PAPER]}, server.origin)
            self.assertEqual(status, 202)
            self.assertEqual(init["status"], "queued")
            status, requested = post("/api/research/tasks/" + init["id"] + "/cancel", {}, server.origin)
            self.assertEqual(status, 200)
            self.assertTrue(requested["cancel_requested"])
            self.assertTrue(released.wait(3))
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request("GET", "/api/research/tasks/" + init["id"])
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["status"], "cancelled")
        finally:
            conn.close()
