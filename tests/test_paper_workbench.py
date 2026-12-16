import json
import sys
import unittest
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import pymupdf

from mcp.client import MCPClient
from mcp.types import MCPServerConfig
from paper_workbench.__main__ import Workbench, WorkbenchServer
from paper_workbench.telemetry import logger


def pdf_bytes(text: str) -> bytes:
    with pymupdf.open() as document:
        document.new_page().insert_text((40, 40), text)
        return document.tobytes()


class WorkbenchHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.pdf_dir = Path(folder.name)
        (cls.pdf_dir / "readings.pdf").write_bytes(pdf_bytes("Calibration results for bearing vibration"))
        (cls.pdf_dir / "references.pdf").write_bytes(pdf_bytes("Bearing load experiments"))
        cls.workbench = Workbench(cls.pdf_dir)
        cls.server = WorkbenchServer(0, cls.workbench)
        cls.addClassCleanup(cls.server.server_close)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls.thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, method, path, *, json_data=None, body=None, headers=None):
        if json_data is not None:
            body = json.dumps(json_data).encode("utf-8")
            headers = {"Origin": self.server.origin, "Content-Type": "application/json", **(headers or {})}
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        finished = Event()
        serve_request = self.server.finish_request

        def finish_request(*args):
            try:
                return serve_request(*args)
            finally:
                finished.set()

        try:
            with patch.object(self.server, "finish_request", finish_request):
                connection.request(method, path, body=body, headers=headers or {})
                response = connection.getresponse()
                content = response.read()
                self.assertTrue(finished.wait(5))
                if response.headers.get_content_type() == "application/json":
                    content = json.loads(content)
                return response.status, response.headers, content
        finally:
            connection.close()

    def test_health_checks_do_not_wait_for_agent(self):
        with self.workbench.lock:
            for path, expected in (("/healthz", "ok"), ("/readyz", "ready")):
                status, headers, payload = self.request("GET", path)
                self.assertEqual((status, payload), (200, {"status": expected}))
                self.assertEqual(headers["Cache-Control"], "no-store")
                self.assertRegex(headers["X-Request-ID"], r"^[a-f0-9]{32}$")

    def test_question_trace_correlates_without_logging_content(self):
        with self.assertLogs(logger, level="INFO") as captured:
            status, headers, turn = self.request("POST", "/api/ask", json_data={"question": "bearing vibration"})
        self.assertEqual(status, 200)
        self.assertEqual(turn["trace"]["request_id"], headers["X-Request-ID"])
        record = json.loads(captured.records[0].getMessage())
        self.assertEqual(record["request_id"], turn["trace"]["request_id"])
        self.assertEqual(record["outcome"], "answered")
        self.assertGreater(record["citation_count"], 0)
        self.assertTrue(record["stages"])
        self.assertNotIn("bearing vibration", captured.output[0])
        self.assertNotIn("readings.pdf", captured.output[0])

    def test_comparison_trace_correlates_and_counts_gaps(self):
        report = {"rows": [{"cells": {"results": {"text": ""}}}],
                  "trace": {"plan_error": None, "events": [{"step": "search", "elapsed_seconds": 0.01}],
                            "usage": {"model_calls": 1, "input_tokens": 125}}}
        with patch.object(self.workbench, "config", {}), patch("paper_workbench.__main__.compare_papers", return_value=report):
            with self.assertLogs(logger) as captured:
                status, headers, received = self.request("POST", "/api/compare", json_data={"focus": "private-focus"})
        self.assertEqual(status, 200)
        self.assertEqual(received["trace"]["request_id"], headers["X-Request-ID"])
        record = json.loads(captured.records[0].getMessage())
        self.assertEqual((record["outcome"], record["empty_cells"], record["input_tokens"]), ("partial", 1, 125))
        self.assertNotIn("private-focus", captured.output[0])

    def test_host_origin_and_body_validation(self):
        status, _, _ = self.request("GET", "/api/state", headers={"Host": "example.invalid"})
        self.assertEqual(status, 403)
        status, _, _ = self.request("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(status, 403)
        status, _, _ = self.request("POST", "/api/reset", json_data={}, headers={"Origin": "http://example.invalid"})
        self.assertEqual(status, 403)
        status, _, _ = self.request("POST", "/api/reset", json_data={}, headers={"Transfer-Encoding": "chunked"})
        self.assertEqual(status, 400)
        status, _, _ = self.request("POST", "/api/reset", json_data={}, headers={"Content-Length": "16385"})
        self.assertEqual(status, 400)

    def test_pdf_route_imports_and_serves_a_new_document(self):
        content = pdf_bytes("Results of the tuning procedure")
        status, _, result = self.request("POST", "/api/import", body=content,
                                         headers={"Origin": self.server.origin, "Content-Type": "application/pdf",
                                                  "X-PDF-Name": "tuning.pdf"})
        self.assertEqual((status, result["duplicate"]), (200, False))
        status, headers, returned = self.request("GET", "/api/pdf/" + result["paper_id"])
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/pdf")
        self.assertEqual(returned, content)

    def test_text_source_is_searchable_then_archived(self):
        text = "内部历史试验记录\n参考文献\nHarmonic calibration showed improved repeatability."
        status, _, result = self.request("POST", "/api/text", json_data={"title": "标定试验", "text": text})
        self.assertEqual(status, 200)
        paper_id = result["paper_id"]
        status, _, turn = self.request("POST", "/api/ask",
                                       json_data={"question": "harmonic calibration", "paper_ids": [paper_id]})
        self.assertEqual((status, turn["trace"]["status"]), (200, "answered"))
        self.assertEqual(turn["evidence"][0]["page"], 1)
        status, _, pdf = self.request("GET", f"/api/pdf/{paper_id}")
        self.assertEqual(status, 200)
        with pymupdf.open(stream=pdf) as source:
            self.assertEqual(source.embfile_get("source.txt").decode(), text)

        status, _, state = self.request("POST", "/api/remove", json_data={"paper_id": paper_id})
        self.assertEqual(status, 200)
        self.assertEqual(state["turns"], [])
        self.assertIsNone(state["comparison"])
        self.assertNotIn(paper_id, [paper["id"] for paper in state["papers"]])
        self.assertEqual(self.request("GET", f"/api/pdf/{paper_id}")[0], 404)
        self.assertEqual(len(list((self.pdf_dir / ".archive").glob("*/标定试验.pdf"))), 1)
        self.assertNotIn(paper_id, Workbench(self.pdf_dir).corpus.papers)

    def test_offline_policy_rejects_model_connection(self):
        with patch.object(self.workbench, "offline_only", True):
            with patch("paper_workbench.__main__.validate_deepseek_key") as validate:
                status, _, _ = self.request("POST", "/api/connect", json_data={"key": "external-key"})
        self.assertEqual(status, 400)
        validate.assert_not_called()

    def test_unexpected_error_keeps_key_and_url_out_of_logs(self):
        with patch.object(self.workbench, "connect", side_effect=RuntimeError("private-key")):
            with self.assertLogs(logger) as captured:
                status, _, payload = self.request("POST", "/api/connect", json_data={"key": "private-key"})
                missing, _, _ = self.request("GET", "/unknown?value=private-query")
        self.assertEqual((status, missing), (500, 404))
        self.assertNotIn("private-key", json.dumps(payload))
        self.assertNotIn("private-key", str(captured.output))
        self.assertNotIn("private-query", str(captured.output))
        self.assertEqual(json.loads(captured.records[0].getMessage())["error_type"], "RuntimeError")


class OllamaAgentTests(unittest.TestCase):
    def test_workbench_routes_tool_results_back_to_local_model(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        pdf_dir = Path(folder.name)
        (pdf_dir / "readings.pdf").write_bytes(pdf_bytes("Calibration results for bearing vibration"))
        (pdf_dir / "references.pdf").write_bytes(pdf_bytes("Bearing load experiments"))
        workbench = Workbench(pdf_dir, offline_only=True)
        paper = next(item for item in workbench.corpus.chunks if item.source_file == "readings.pdf")
        other = next(item for item in workbench.corpus.chunks if item.source_file == "references.pdf")
        requests = []

        def tool(name, **arguments):
            return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}

        hit = tool("retrieve_chunks", query="bearing vibration", paper_ids=[paper.paper_id])
        final = {"content": json.dumps({"answer": f"Calibration results [{paper.chunk_id}]",
                                        "citation_ids": [paper.chunk_id]})}
        replies = iter([
            hit, final,
            tool("retrieve_chunks", query="bearing vibration", paper_ids=[other.paper_id]),
            hit, {"content": "Result without the required citation JSON."},
            tool("read_page", paper_id=paper.paper_id, page=paper.page), final,
            hit, {"content": f"Calibration results, source: {paper.chunk_id}."},
            {"content": json.dumps({"answer": "Calibration results", "citation_ids": [paper.chunk_id]})},
        ])

        def mock_open(request, *, timeout):
            url = urlsplit(request.full_url)
            self.assertEqual(url.netloc, "127.0.0.1:11434")
            self.assertGreater(timeout, 0)
            requests.append((url.path, json.loads(request.data)))
            if url.path == "/api/show":
                frames = [{"capabilities": ["tools"], "model_info": {"general.architecture": "qwen3"}}]
            else:
                self.assertEqual(url.path, "/api/chat")
                frames = [{"message": next(replies), "done": False},
                          {"done": True, "prompt_eval_count": 40, "eval_count": 10}]
            return BytesIO("\n".join(map(json.dumps, frames)).encode("utf-8"))

        with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=mock_open)):
            workbench.connect_ollama("qwen3:4b")
            state = workbench.state()
            self.assertEqual((state["mode"], state["model_provider"]), ("agent", "ollama"))
            turns = [workbench.ask(question, [paper.paper_id]) for question in
                     ("Summarize the bearing vibration calibration", "Verify the original PDF page",
                      "Find the bearing calibration results again")]

        self.assertEqual(requests[0], ("/api/show", {"model": "qwen3:4b"}))
        _, first_chat = requests[1]
        self.assertEqual([schema["function"]["name"] for schema in first_chat["tools"]],
                         ["search_papers", "retrieve_chunks", "read_page"])
        self.assertFalse(first_chat["think"])
        self.assertEqual(first_chat["options"]["num_ctx"], 8192)
        next_payload = json.loads(requests[3][1]["messages"][-1]["content"])
        self.assertEqual(next_payload["conversation"]["recent_turns"][0]["question"],
                         "Summarize the bearing vibration calibration")
        self.assertNotIn("answer", next_payload["conversation"]["recent_turns"][0])
        for index, name in ((2, "retrieve_chunks"), (4, "retrieve_chunks"), (5, "retrieve_chunks"), (7, "read_page")):
            _, request = requests[index]
            assistant, result = request["messages"][-2:]
            function = assistant["tool_calls"][0]["function"]
            self.assertEqual((function["name"], result["tool_name"]), (name, name))
            self.assertIsInstance(function["arguments"], dict)
            content = json.loads(result["content"])
            if index == 4:
                self.assertIn("outside the selected scope", content["error"])
            else:
                self.assertEqual(content["chunks"][0]["chunk_id"], paper.chunk_id)
        self.assertIn("invalid_output_format", requests[6][1]["messages"][-1]["content"])
        self.assertTrue(requests[6][1]["tools"])
        repair = requests[-1][1]
        self.assertNotIn("tools", repair)
        self.assertEqual(repair["format"]["properties"]["citation_ids"]["items"]["enum"], [paper.chunk_id])
        self.assertIn(paper.chunk_id, json.loads(repair["messages"][-1]["content"])["previous_draft"])
        self.assertIn(f"[{paper.chunk_id}]", turns[2]["answer"])
        self.assertEqual(turns[2]["trace"]["status"], "answered")
        expected = ([('retrieve_chunks', 1)], [('retrieve_chunks', 1), ('retrieve_chunks', 2), ('read_page', 4)])
        for turn, actions in zip(turns, expected):
            trace = turn["trace"]
            self.assertEqual((trace["status"], trace["agent_stop_reason"]), ("answered", "model_finished"))
            self.assertEqual(trace["retrieval_scope"], (paper.paper_id,))
            self.assertEqual(trace["cited_ids"], (paper.chunk_id,))
            self.assertEqual(trace["model_usage"], [{"input_tokens": 40, "output_tokens": 10}] * (actions[-1][1] + 1))
            self.assertEqual([(call["name"], call["origin"], call["model_turn"]) for call in trace["tool_calls"]],
                             [(name, "model", model_turn) for name, model_turn in actions])
            self.assertEqual(trace["stages"][1]["name"], "mcp_list_tools")
            self.assertTrue(all(call["mcp"] == {"server": "paper-library", "method": "tools/call"}
                                for call in trace["tool_calls"]))


class PaperMCPStdioTests(unittest.TestCase):
    def test_external_client_discovers_and_calls_scoped_pdf_tools_over_stdio(self):
        with TemporaryDirectory() as folder:
            pdf_dir = Path(folder)
            (pdf_dir / "calibration.pdf").write_bytes(pdf_bytes("Calibration result is 97 percent."))
            (pdf_dir / "private.pdf").write_bytes(pdf_bytes("Private result is 88 percent."))
            papers = {item.source_file: item for item in Workbench(pdf_dir).corpus.chunks}
            public = papers["calibration.pdf"]
            private = papers["private.pdf"]
            client = MCPClient(MCPServerConfig(
                name="paper-library", command=sys.executable,
                args=["-X", "utf8", "-m", "paper_mcp", "--paper-dir", folder, "--paper-id", public.paper_id],
                timeout=10,
            ))
            try:
                client.connect()
                tools = client.list_tools()
                self.assertEqual({tool.tool_name for tool in tools}, {"search_papers", "retrieve_chunks", "read_page"})
                self.assertTrue(all(tool.read_only for tool in tools))
                catalog = json.loads(client.call_tool("search_papers", {"query": ""}))
                self.assertEqual([item["paper_id"] for item in catalog["papers"]], [public.paper_id])
                denied = client.call_tool_result("read_page", {"paper_id": private.paper_id, "page": 1})
                self.assertTrue(denied["isError"])
                self.assertIn("outside the selected scope", denied["content"][0]["text"])
                hits = json.loads(client.call_tool("retrieve_chunks", {"query": "calibration result"}))
                self.assertEqual([item["chunk_id"] for item in hits["chunks"]], [public.chunk_id])
                page = json.loads(client.call_tool("read_page", {"paper_id": public.paper_id, "page": 1}))
                self.assertEqual(page["chunks"][0]["chunk_id"], public.chunk_id)
                self.assertIn("97 percent", page["chunks"][0]["text"])
            finally:
                client.disconnect()


class LibraryLifecycleTests(unittest.TestCase):
    def test_empty_library_can_start_and_reindex_after_removing_last_item(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "new-library"
            workbench = Workbench(folder, offline_only=True)
            self.assertEqual(workbench.state()["papers"], [])
            first = workbench.import_text("初次验证", "跨负载振动诊断验证结果")
            self.assertEqual(workbench.ask("跨负载振动诊断")["trace"]["status"], "answered")
            workbench.remove_paper(first["paper_id"])
            self.assertEqual(workbench.ask("跨负载振动诊断")["trace"]["status"], "no_evidence")
            self.assertEqual(Workbench(folder).state()["papers"], [])


if __name__ == "__main__":
    unittest.main()
