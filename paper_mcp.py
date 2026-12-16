"""MCP access to the read-only PDF tools used by the paper agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import replace
from itertools import count
from pathlib import Path

from mcp.client import MCPClient
from mcp.types import MCP_PROTOCOL_VERSION, MCPServerConfig, make_notification, make_request
from paper_agent import DEFAULT_PAPER_DIR, Evidence, load_pdf_corpus, validate_ollama_model
from paper_corpus import PdfCorpus
from paper_discovery import DiscoveryError, PaperDiscovery
from paper_tools import execute_tool, paper_tool_specs
from paper_visuals import VISION_KIND

SUPPORTED_VERSIONS = ("2025-03-26", MCP_PROTOCOL_VERSION)
DISCOVERY_TOOLS = {
    "search_academic_papers": {
        "description": "Search public bibliographic metadata on arXiv and OpenAlex. Sends the search terms online.",
        "properties": {"query": {"type": "string", "maxLength": 250},
                       "english_query": {"type": "string", "maxLength": 250},
                       "source": {"type": "string", "enum": ["arxiv", "openalex", "both"]}},
        "required": ["query"],
    },
    "get_academic_paper": {
        "description": "Read public metadata for an arXiv or OpenAlex paper identifier.",
        "properties": {"key": {"type": "string", "maxLength": 120}},
        "required": ["key"],
    },
}


def error_response(request_id: int | str | None, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class PaperMCPServer:
    name = "paper-library"

    def __init__(self, corpus: PdfCorpus, scope: tuple[str, ...] = (), *, discovery: PaperDiscovery | None = None):
        if any(key not in corpus.papers for key in scope):
            raise ValueError("Unknown paper in MCP scope.")
        self.corpus = corpus
        self.scope = scope
        self.discovery = discovery
        self.version: str | None = None
        self.ready = False
        self.tools = {tool["name"]: {"name": tool["name"], "description": tool["description"],
                                     "inputSchema": tool["input_schema"], "annotations": {"readOnlyHint": True}}
                      for tool in paper_tool_specs(bool(getattr(corpus, "vision_model", None)))}
        if discovery is not None:
            for name, spec in DISCOVERY_TOOLS.items():
                self.tools[name] = {"name": name, "description": spec["description"],
                                    "inputSchema": {"type": "object", "properties": spec["properties"],
                                                    "required": spec["required"], "additionalProperties": False},
                                    "annotations": {"readOnlyHint": True, "openWorldHint": True}}

    def handle(self, request: object) -> dict | None:
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            return error_response(None, -32600, "Invalid Request")
        method = request["method"]
        if "id" not in request:
            if method == "notifications/initialized" and self.version is not None:
                self.ready = True
            return None
        request_id = request["id"]
        if type(request_id) not in (int, str):
            return error_response(None, -32600, "Invalid Request ID")
        params = request.get("params", {})
        if not isinstance(params, dict):
            return error_response(request_id, -32602, "Expected an object for params")

        if method == "initialize":
            version = params.get("protocolVersion")
            if self.version is not None or not isinstance(version, str):
                return error_response(request_id, -32602, "Invalid initialization")
            self.version = version if version in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
            result = {"protocolVersion": self.version, "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": self.name, "version": "1.0.0"}}
        elif method == "ping":
            result = {}
        elif not self.ready:
            return error_response(request_id, -32002, "MCP session is not initialized")
        elif method == "tools/list":
            result = {"tools": list(self.tools.values())}
        elif method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in self.tools:
                return error_response(request_id, -32602, "Unknown paper tool")
            try:
                arguments = params.get("arguments", {})
                if name in DISCOVERY_TOOLS:
                    if not isinstance(arguments, dict) or arguments.keys() - DISCOVERY_TOOLS[name]["properties"].keys():
                        raise DiscoveryError("Invalid academic tool arguments.")
                    if name == "search_academic_papers":
                        reply = self.discovery.search(arguments.get("query"), arguments.get("english_query", ""),
                                                      arguments.get("source", "both"), limit=4)
                    else:
                        reply = self.discovery.lookup(arguments.get("key")).public()
                else:
                    reply, _ = execute_tool(self.corpus, name, arguments, self.scope)
            except DiscoveryError as exc:
                reply = {"error": str(exc), "status": exc.status, "retry_after": exc.retry_after}
            except Exception:
                reply = {"error": "The paper tool failed to read the local index."}
            result = {"content": [{"type": "text", "text": json.dumps(reply, ensure_ascii=False)}],
                      "isError": "error" in reply}
        else:
            return error_response(request_id, -32601, "Method not found")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}


class EmbeddedPaperTransport:
    """Exchange MCP messages in process so the workbench can reuse its live PDF index."""

    def __init__(self, server: PaperMCPServer):
        self.server = server
        self.request_ids = count(1)
        self.alive = False

    def start(self) -> None:
        self.alive = True

    def stop(self) -> None:
        self.alive = False

    def request(self, method: str, params: dict | None = None, timeout: int | None = None) -> dict:
        message = self.server.handle(make_request(method, params, next(self.request_ids)))
        if not message or "error" in message:
            raise RuntimeError(message["error"]["message"] if message else "Missing MCP response")
        return message["result"]

    def notify(self, method: str, params: dict | None = None) -> None:
        self.server.handle(make_notification(method, params))


class PaperMCPClient(MCPClient):
    def __init__(self, corpus: PdfCorpus, scope: tuple[str, ...], *, discovery: PaperDiscovery | None = None):
        super().__init__(MCPServerConfig(name=PaperMCPServer.name))
        self.corpus = corpus
        self.scope = scope
        self.discovery = discovery
        self.evidence_by_id = {item.chunk_id: item for item in corpus.chunks}

    def _make_transport(self) -> EmbeddedPaperTransport:
        return EmbeddedPaperTransport(PaperMCPServer(self.corpus, self.scope, discovery=self.discovery))

    def __enter__(self) -> PaperMCPClient:
        try:
            self.connect()
        except Exception:
            self.disconnect()
            raise
        return self

    def __exit__(self, *_exc) -> None:
        self.disconnect()

    def call_paper_tool(self, name: str, arguments: dict) -> tuple[dict, tuple[Evidence, ...]]:
        try:
            result = self.call_tool_result(name, arguments)
        except RuntimeError as exc:
            return {"error": str(exc)}, ()
        reply = json.loads(result["content"][0]["text"])
        visuals = getattr(self.corpus, "visual_evidence", {})
        evidence = []
        for item in reply.get("chunks", ()):
            if item["kind"] == VISION_KIND:
                paper = self.corpus.papers[item["paper_id"]]
                source = replace(paper, chunk_id=item["chunk_id"], page=item["page"], text=item["text"],
                                 terms=(), kind=VISION_KIND)
            else:
                source = visuals.get(item["chunk_id"]) or self.evidence_by_id[item["chunk_id"]]
            evidence.append(source)
        return reply, tuple(evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only PDF library MCP server (stdio)")
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--hybrid", action="store_true", help="Use locally installed embedding and reranking models")
    parser.add_argument("--paper-id", action="append", default=[], help="Restrict access to this paper ID (repeatable)")
    parser.add_argument("--vision-model", help="Local Ollama page-reading model, e.g. qwen3-vl:2b")
    parser.add_argument("--academic-search", action="store_true", help="Expose read-only arXiv / OpenAlex tools")
    args = parser.parse_args()
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        if args.vision_model:
            try:
                validate_ollama_model(args.vision_model, capability="vision")
            except ValueError as exc:
                parser.error(str(exc))
        corpus = load_pdf_corpus(args.paper_dir, use_models=args.hybrid, allow_empty=True,
                                 vision_model=args.vision_model)
        discovery = (PaperDiscovery(openalex_key=os.environ.get("OPENALEX_API_KEY", "").strip(),
                                    extra_hosts=tuple(os.environ.get("PAPER_OA_PDF_HOSTS", "").lower().split()))
                     if args.academic_search else None)
        server = PaperMCPServer(corpus, tuple(dict.fromkeys(args.paper_id)), discovery=discovery)
        for line in sys.stdin.buffer:
            try:
                request = json.loads(line)
            except ValueError:
                response = error_response(None, -32700, "Parse error")
            else:
                response = server.handle(request)
            if response is not None:
                output.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))
                output.flush()


if __name__ == "__main__":
    main()
