"""Run with python -m paper_workbench."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import deque
from dataclasses import asdict
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory, mkdtemp
from threading import Lock
from time import perf_counter
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from config import DEFAULTS
from paper_agent import DEFAULT_PAPER_DIR, build_paper_pipeline, load_pdf_corpus, validate_deepseek_key, validate_ollama_model
from paper_corpus import LEXICAL_TOKENIZERS
from paper_discovery import DiscoveryError, OpenPaperRecords, PaperDiscovery, Publication
from paper_qdrant import QdrantConfig
from paper_research import RESEARCH_MODEL, ResearchError, ResearchLimits, ResearchManager
from paper_visuals import VISION_KIND
from paper_workbench.comparison import MAX_PAPERS, compare_papers, export_markdown
from paper_workbench.research_evidence import ReportError, compile_evidence, extract_profiles
from paper_workbench.research_reports import ReportStore, report_markdown, report_text, with_links
from paper_workbench.telemetry import ask_summary, comparison_summary, configure_logging, write_request
from paper_workbench.text_source import MAX_TEXT_CHARS, text_pdf
from providers import bare_model, detect_provider

STATIC = Path(__file__).with_name("static")
MODEL = "deepseek-flash"
MAX_PDF_SIZE = 30 * 1024 * 1024
HTTP_IDLE_TIMEOUT = 15
BODY_TIMEOUT = 30
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "application/javascript")}
POST_ROUTES = {"/api/ask", "/api/compare", "/api/connect", "/api/reset", "/api/import", "/api/text", "/api/remove"}
DISCOVERY_ROUTES = {"/api/discovery/search", "/api/discovery/lookup", "/api/discovery/import"}
POST_ROUTES.update(DISCOVERY_ROUTES)
GET_ROUTES = {*ASSETS, "/api/state", "/healthz", "/readyz"}
RESEARCH_TASKS = "/api/research/tasks"
RESEARCH_TASK_PATH = re.compile(r"/api/research/tasks/([a-f0-9]{32})")
RESEARCH_CANCEL_PATH = re.compile(r"/api/research/tasks/([a-f0-9]{32})/cancel")
RESEARCH_REPORTS = "/api/research/reports"
REPORT_HISTORY_PATH = re.compile(r"/api/research/reports/([a-f0-9]{32})/versions")
REPORT_VERSION_PATH = re.compile(r"/api/research/reports/([a-f0-9]{32})/versions/([1-9]\d{0,8})"
                                 r"(?:(/export\.(?:md|json))|/sources/(pdf-[a-f0-9]{12}))?")
POST_ROUTES.add(RESEARCH_TASKS)
GET_ROUTES.add(RESEARCH_TASKS)
POST_ROUTES.add(RESEARCH_REPORTS)
GET_ROUTES.add(RESEARCH_REPORTS)
NOTE_PATH = re.compile(r"/api/notes/(\d{1,10})\.md")
COMPARISON_PATH = re.compile(r"/api/comparisons/(\d{1,10})\.md")
PDF_PATH = re.compile(r"/api/pdf/(pdf-[a-f0-9]{12})")


class Workbench:
    def __init__(self, pdf_dir: Path, *, tokenizer: str = "bigram", parent_child: bool = False,
                 offline_only: bool = False, qdrant: QdrantConfig | None = None, vision_model: str | None = None,
                 discovery: PaperDiscovery | None = None):
        self.pdf_dir = pdf_dir.resolve()
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant = qdrant
        self.vision_model = vision_model
        self.discovery = discovery
        self.open_records = OpenPaperRecords(self.pdf_dir)
        self.corpus = load_pdf_corpus(self.pdf_dir, use_models=False, allow_empty=True, tokenizer=tokenizer,
                                     parent_child=parent_child, qdrant=qdrant, vision_model=vision_model)
        self.corpus.prepare_vectors()
        self.pipeline = build_paper_pipeline(self.corpus)
        self.config: dict | None = None
        self.offline_only = offline_only
        self.turns: deque[dict] = deque(maxlen=30)
        self.comparisons: deque[dict] = deque(maxlen=10)
        self.lock = Lock()
        self.upload_lock = Lock()
        self.model_lock = Lock()
        self.research = ResearchManager(self.model_lock)
        self.reports = ReportStore(self.pdf_dir)
        self.report_lock = Lock()

    def pdf_path(self, paper_id: str) -> Path | None:
        paper = self.corpus.papers.get(paper_id)
        if paper and paper.source_file:
            candidate = self.pdf_dir / paper.source_file
            if not candidate.is_symlink() and candidate.resolve().parent == self.pdf_dir and candidate.is_file():
                return candidate
        return None

    def state(self) -> dict:
        model = self.config.get("model", MODEL) if self.config is not None else MODEL
        return {"mode": "agent" if self.config is not None else "offline", "model": bare_model(model),
                "model_provider": detect_provider(model) if self.config is not None else None,
                "offline_only": self.offline_only, "vision_model": self.vision_model,
                "academic_search": self.discovery is not None,
                "research_enabled": self.config is not None and self.config.get("model") == RESEARCH_MODEL
                and self.vision_model is None,
                "retrieval": self.corpus.retrieval_mode, "vector_status": self.corpus.vector_status,
                "tokenizer": self.corpus.tokenizer_mode,
                "chunk_count": len(self.corpus.chunks),
                "papers": [{"id": item.paper_id, "name": item.source_file or item.title, "title": item.title,
                            "page_count": self.corpus.page_counts[item.paper_id],
                            "chunk_count": self.corpus.chunk_counts[item.paper_id]}
                           for item in self.corpus.papers.values()], "turns": list(self.turns),
                "comparison": self.comparisons[-1] if self.comparisons else None}

    def connect(self, key: str) -> None:
        if self.offline_only:
            raise ValueError("当前工作台仅使用本地知识库，外部模型已禁用。")
        config = {**DEFAULTS, "model": MODEL, "deepseek_api_key": key}
        config["deepseek_api_key"] = validate_deepseek_key(config, interactive=False)
        self.configure_model(config)

    def connect_ollama(self, model: str) -> None:
        validate_ollama_model(model)
        self.configure_model({**DEFAULTS, "model": f"ollama/{model}", "_paper_ollama_lock": self.model_lock})

    def configure_model(self, config: dict) -> None:
        corpus = self.load_index(use_models=True)
        self.pipeline = build_paper_pipeline(corpus, config if corpus.chunks else None, real_pdfs=True)
        self.corpus = corpus
        self.config = config
        self.corpus.prepare_vectors()
        self.turns.clear()

    def load_index(self, *, use_models: bool, extra_pdf: Path | None = None, exclude_pdf: Path | None = None):
        return load_pdf_corpus(self.pdf_dir, use_models=use_models, tokenizer=self.corpus.tokenizer_mode,
                               parent_child=self.corpus.parent_child, allow_empty=True,
                               extra_pdf=extra_pdf, exclude_pdf=exclude_pdf, qdrant=self.qdrant,
                               vision_model=self.vision_model, previous=self.corpus if extra_pdf is not None else None)

    def import_text(self, title: str, text: str) -> dict:
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 100:
            raise ValueError("请输入 1 至 100 字符的资料标题。")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_TEXT_CHARS:
            raise ValueError(f"请输入 1 至 {MAX_TEXT_CHARS} 字符的资料正文。")
        title = title.strip()
        return self.import_pdf(f"{title}.pdf", text_pdf(title, text.strip()))

    def remove_paper(self, paper_id: str) -> None:
        path = self.pdf_path(paper_id) if isinstance(paper_id, str) else None
        if path is None:
            raise ValueError("资料已不在知识库，请刷新后重试。")
        corpus = self.load_index(use_models=self.config is not None, exclude_pdf=path)
        pipeline = build_paper_pipeline(corpus, self.config if corpus.chunks else None, real_pdfs=True)
        archive = self.pdf_dir / ".archive"
        archive.mkdir(exist_ok=True)
        if archive.is_symlink() or archive.resolve().parent != self.pdf_dir:
            raise ValueError("知识库归档目录无效。")
        archived = Path(mkdtemp(dir=archive)) / path.name
        path.rename(archived)
        self.corpus = corpus
        self.pipeline = pipeline
        self.corpus.prepare_vectors()
        self.turns.clear()
        self.comparisons.clear()

    def import_pdf(self, name: str, content: bytes | bytearray, *,
                   open_source: tuple[Publication, str] | None = None) -> dict:
        if (not name or len(name) > 180 or name != name.strip() or Path(name).suffix.lower() != ".pdf"
                or re.search(r'[\x00-\x1f<>:"/\\|?*]', name) or PureWindowsPath(name).is_reserved()):
            raise ValueError("请选择文件名有效的 PDF。")
        if not content or len(content) > MAX_PDF_SIZE or b"%PDF-" not in content[:1024]:
            raise ValueError("请选择 30 MB 以内、格式有效的 PDF。")
        digest = sha256(content).digest()
        for paper in self.corpus.papers.values():
            path = self.pdf_path(paper.paper_id)
            if path is None or path.stat().st_size != len(content):
                continue
            with path.open("rb") as pdf:
                existing = sha256()
                for block in iter(lambda: pdf.read(1024 * 1024), b""):
                    existing.update(block)
            if existing.digest() == digest:
                result = {"state": self.state(), "paper_id": paper.paper_id, "duplicate": True}
                if open_source:
                    result["provenance"] = self.open_records.write(
                        paper.paper_id, path.name, digest.hex(), len(content), *open_source)
                return result

        target = self.pdf_dir / name
        if target.exists():
            raise ValueError("论文库已有同名 PDF，请改名后再导入。")
        paper_id = f"pdf-{sha256(name.encode('utf-8')).hexdigest()[:12]}"
        provenance = None
        with TemporaryDirectory(prefix=".import-", dir=self.pdf_dir, ignore_cleanup_errors=True) as temp_dir:
            staged = Path(temp_dir) / name
            staged.write_bytes(content)
            corpus = self.load_index(use_models=self.config is not None, extra_pdf=staged)
            pipeline = build_paper_pipeline(corpus, self.config, real_pdfs=True)
            pipeline.memory = self.pipeline.memory
            pipeline.last_trace = self.pipeline.last_trace
            if open_source:
                # A record left by a failed publish is inactive until its PDF and hash match.
                provenance = self.open_records.write(paper_id, name, digest.hex(), len(content), *open_source)
            try:
                if os.name == "nt":
                    # Windows rename is atomic and refuses to overwrite an existing destination.
                    staged.rename(target)
                else:
                    os.link(staged, target)
            except FileExistsError:
                raise ValueError("论文库已有同名 PDF，请改名后再导入。") from None
            corpus.record_published_pdf(paper_id, target)
            self.corpus = corpus
            self.pipeline = pipeline
            self.corpus.prepare_vectors()
        result = {"state": self.state(), "paper_id": paper_id, "duplicate": False}
        if provenance is not None:
            result["provenance"] = provenance
        return result

    def open_duplicate(self, paper: Publication) -> dict | None:
        record = self.open_records.find(paper, self.pdf_path)
        if record is None:
            return None
        return {"state": self.state(), "paper_id": record["paper_id"], "duplicate": True, "provenance": record}

    def paper_scope(self, paper_ids: list[str] | None) -> tuple[str, ...]:
        if paper_ids is None:
            return ()
        if not isinstance(paper_ids, list) or any(
                not isinstance(key, str) or key not in self.corpus.papers for key in paper_ids):
            raise ValueError("检索范围包含无效论文，请刷新后重试。")
        return tuple(dict.fromkeys(paper_ids))

    def compare(self, focus: str, paper_ids: list[str] | None) -> dict:
        scope = self.paper_scope(paper_ids) or tuple(self.corpus.papers)
        if not 2 <= len(scope) <= MAX_PAPERS:
            raise ValueError(f"请选择 2 至 {MAX_PAPERS} 篇论文进行对比。")
        if self.config is None:
            raise ValueError("请先连接模型，再生成论文对比表。")
        report = compare_papers(self.corpus, self.config, scope, focus)
        report["id"] = self.comparisons[-1]["id"] + 1 if self.comparisons else 1
        self.comparisons.append(report)
        return report

    def export_comparison(self, report_id: int) -> bytes | None:
        report = next((item for item in self.comparisons if item["id"] == report_id), None)
        return export_markdown(report) if report is not None else None

    def ask(self, question: str, paper_ids: list[str] | None = None) -> dict:
        answer = self.pipeline.ask(question, paper_scope=self.paper_scope(paper_ids))
        trace = self.pipeline.last_trace
        assert trace is not None
        by_id = {item.chunk_id: item for item in self.corpus.chunks}
        by_id.update(self.corpus.visual_evidence)
        by_id.update((item.chunk_id, item) for item in self.pipeline.last_evidence)
        evidence_ids = tuple(dict.fromkeys((*trace.cited_ids, *trace.retrieved_ids)))
        turn = {"id": trace.turn_id, "question": question, "answer": answer.rsplit("\n\n引用\n", 1)[0],
                "trace": asdict(trace), "evidence": [asdict(by_id[key]) for key in evidence_ids if key in by_id]}
        turn["trace"]["vector_status"] = self.corpus.vector_status
        turn["trace"]["retrieval"] = self.corpus.retrieval_mode
        self.turns.append(turn)
        return turn

    def export_note(self, turn_id: int) -> bytes | None:
        turn = next((item for item in self.turns if item["id"] == turn_id), None)
        if turn is None:
            return None
        by_id = {item["chunk_id"]: item for item in turn["evidence"]}
        answer = escape(turn["answer"], quote=False)
        citations = []
        for index, key in enumerate(turn["trace"]["cited_ids"], 1):
            source = by_id[key]
            answer = answer.replace(f"[{key}]", f"[{index}]")
            name = escape(source["source_file"] or source["title"], quote=False)
            text = escape(source["text"], quote=False)
            quote = "\n".join(f"> {line}" for line in text.splitlines())
            label = " · 视觉模型读取" if source["kind"] == VISION_KIND else ""
            citations.append(f"[{index}] {name} · PDF 第 {source['page']} 页{label}\n\n{quote}")
        sections = [f"# 研发调研笔记 · 第 {turn_id} 轮", "## 问题\n\n" + escape(turn["question"], quote=False),
                    "## 回答\n\n" + answer]
        if citations:
            sections.append("## 引用证据\n\n" + "\n\n".join(citations))
        return ("\n\n".join(sections) + "\n").encode("utf-8")


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, port: int, workbench: Workbench):
        self.workbench = workbench
        super().__init__(("127.0.0.1", port), Handler)
        self.host_header = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host_header}"


class Handler(BaseHTTPRequestHandler):
    server: WorkbenchServer
    timeout = HTTP_IDLE_TIMEOUT

    def log_message(self, *_args):
        pass

    def route_name(self, path: str) -> str:
        if REPORT_HISTORY_PATH.fullmatch(path):
            return "/api/research/reports/{id}/versions"
        if self.command == "POST":
            if RESEARCH_CANCEL_PATH.fullmatch(path):
                return "/api/research/tasks/{id}/cancel"
            return path if path in POST_ROUTES else "unmatched"
        if path in GET_ROUTES:
            return path
        if match := REPORT_VERSION_PATH.fullmatch(path):
            suffix = match[3] or ("/sources/{paper_id}" if match[4] else "")
            return "/api/research/reports/{id}/versions/{version}" + suffix
        for pattern, name in ((RESEARCH_TASK_PATH, "/api/research/tasks/{id}"),
                              (PDF_PATH, "/api/pdf/{id}"), (NOTE_PATH, "/api/notes/{id}.md"),
                              (COMPARISON_PATH, "/api/comparisons/{id}.md")):
            if pattern.fullmatch(path):
                return name
        return "unmatched"

    def serve_route(self, dispatch) -> None:
        self.request_id = uuid4().hex
        self.response_status = None
        self.summary = {}
        route = "unmatched"
        start = perf_counter()
        try:
            path = urlsplit(self.path).path if self.command == "GET" else self.path
            route = self.route_name(path)
            if self.headers.get_all("Host") != [self.server.host_header]:
                self.send_json(403, {"error": "请使用工作台的本机地址。"})
            elif (self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}
                  or (self.command == "POST" and self.headers.get_all("Origin") != [self.server.origin])):
                self.send_json(403, {"error": "只接受来自本机工作台的请求。"})
            else:
                dispatch(path)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.summary["connection"] = "disconnected"
        except Exception as exc:
            self.summary["error_type"] = type(exc).__name__
            if self.response_status is None:
                self.send_json(500, {"error": "工作台无法完成这次操作。"})
        finally:
            if route not in {"/healthz", "/readyz"} or self.response_status != 200:
                write_request({"request_id": self.request_id, "method": self.command, "route": route,
                               "status": self.response_status, "elapsed_ms": round((perf_counter() - start) * 1000, 3),
                               **self.summary})

    def send_headers(self, code: int, content_type: str, size: int, *, download: str | None = None) -> None:
        self.response_status = code
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Request-ID", self.request_id)
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if download is not None:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()

    def send_json(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_headers(code, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def do_GET(self):
        self.serve_route(self.get_route)

    def get_route(self, path: str) -> None:
        workbench = self.server.workbench
        if path == "/healthz":
            self.send_json(200, {"status": "ok"})
        elif path == "/readyz":
            ready = workbench.pdf_dir.is_dir() and all((STATIC / file).is_file() for file, _ in ASSETS.values())
            self.send_json(200 if ready else 503, {"status": "ready" if ready else "not_ready"})
        elif path in ASSETS:
            file, mime = ASSETS[path]
            data = (STATIC / file).read_bytes()
            self.send_headers(200, f"{mime}; charset=utf-8", len(data))
            self.wfile.write(data)
        elif path == "/api/state":
            with workbench.lock:
                workbench.corpus.prepare_vectors()
                self.send_json(200, workbench.state())
        elif path == RESEARCH_TASKS:
            self.send_json(200, {"tasks": workbench.research.list()})
        elif match := RESEARCH_TASK_PATH.fullmatch(path):
            try:
                self.send_json(200, workbench.research.get(match[1]).snapshot())
            except ResearchError as exc:
                self.send_json(exc.status, {"error": str(exc)})
        elif path == RESEARCH_REPORTS:
            self.send_json(200, {"reports": workbench.reports.list()})
        elif match := REPORT_HISTORY_PATH.fullmatch(path):
            try:
                self.send_json(200, {"versions": workbench.reports.versions(match[1])})
            except ReportError as exc:
                self.send_json(exc.status, {"error": str(exc)})
        elif match := REPORT_VERSION_PATH.fullmatch(path):
            self.read_report_version(match[1], int(match[2]), match[3], match[4])
        elif match := NOTE_PATH.fullmatch(path):
            turn_id = int(match[1])
            with workbench.lock:
                note = workbench.export_note(turn_id)
            if note is None:
                self.send_json(404, {"error": "这轮问答已不在当前会话中。"})
                return
            self.send_headers(200, "text/markdown; charset=utf-8", len(note), download=f"paper-note-{turn_id}.md")
            self.wfile.write(note)
        elif match := COMPARISON_PATH.fullmatch(path):
            report_id = int(match[1])
            with workbench.lock:
                report = workbench.export_comparison(report_id)
            if report is None:
                self.send_json(404, {"error": "这份对比表已不在当前工作台中。"})
                return
            self.send_headers(200, "text/markdown; charset=utf-8", len(report),
                              download=f"paper-comparison-{report_id}.md")
            self.wfile.write(report)
        elif match := PDF_PATH.fullmatch(path):
            pdf = workbench.pdf_path(match[1])
            if pdf is None:
                self.send_json(404, {"error": "论文文件不存在。"})
                return
            with pdf.open("rb") as file:
                self.send_headers(200, "application/pdf", pdf.stat().st_size)
                shutil.copyfileobj(file, self.wfile)
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        self.serve_route(self.post_route)

    def read_body(self, content_type: str, limit: int) -> bytearray:
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Transfer-Encoding") or len(lengths) != 1
                or not re.fullmatch(r"[0-9]{1,10}", lengths[0])
                or self.headers.get_content_type() != content_type or not 1 <= int(lengths[0]) <= limit):
            raise ValueError
        length = int(lengths[0])
        deadline = perf_counter() + BODY_TIMEOUT
        body = bytearray()
        try:
            while len(body) < length:
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(min(self.timeout, remaining))
                block = self.rfile.read1(min(65536, length - len(body)))
                if not block:
                    raise ValueError
                body.extend(block)
        finally:
            self.connection.settimeout(self.timeout)
        return body

    def read_report_version(self, report_id: str, version: int, export: str | None, paper_id: str | None) -> None:
        store = self.server.workbench.reports
        try:
            if paper_id:
                data = store.source(report_id, version, paper_id)
                self.send_headers(200, "application/pdf", len(data))
                self.wfile.write(data)
                return
            report = store.get(report_id, version)
            if export is None:
                self.send_json(200, with_links(report))
                return
            if export == "/export.md":
                data = report_markdown(report, self.server.origin)
                extension, mime = "md", "text/markdown; charset=utf-8"
            else:
                data = json.dumps(with_links(report, self.server.origin), ensure_ascii=False, indent=2).encode("utf-8")
                extension, mime = "json", "application/json; charset=utf-8"
            self.send_headers(200, mime, len(data), download=f"research-{report_id[:8]}-v{version}.{extension}")
            self.wfile.write(data)
        except ReportError as exc:
            self.send_json(exc.status, {"error": str(exc)})

    def post_route(self, path: str) -> None:
        if path == RESEARCH_REPORTS:
            self.write_report()
            return
        if match := REPORT_HISTORY_PATH.fullmatch(path):
            self.write_report(match[1])
            return
        if path == RESEARCH_TASKS:
            self.create_research()
            return
        if match := RESEARCH_CANCEL_PATH.fullmatch(path):
            try:
                task = self.server.workbench.research.get(match[1])
                task.cancel()
                self.send_json(200, task.snapshot())
            except ResearchError as exc:
                self.send_json(exc.status, {"error": str(exc)})
            return
        if path not in POST_ROUTES:
            self.send_json(404, {"error": "操作不存在。"})
            return
        if path in DISCOVERY_ROUTES:
            self.handle_discovery(path)
            return
        if path != "/api/import":
            self.handle_post(path)
            return
        upload_lock = self.server.workbench.upload_lock
        if not upload_lock.acquire(blocking=False):
            self.send_json(409, {"error": "另一份 PDF 正在上传或导入，请稍候。"})
            return
        try:
            self.handle_post(path)
        finally:
            upload_lock.release()

    def write_report(self, report_id: str | None = None) -> None:
        try:
            data = json.loads(self.read_body("application/json", 32768))
            fields = {"base_version", "title", "note", "profiles"} if report_id else {"task_id", "title", "note"}
            if not isinstance(data, dict) or data.keys() - fields:
                raise ValueError()
        except TimeoutError:
            self.send_json(408, {"error": "报告请求上传超时。"})
            return
        except (ValueError, RecursionError):
            self.send_json(400, {"error": "报告请求格式不正确。"})
            return
        workbench = self.server.workbench
        try:
            if report_id:
                result = workbench.reports.revise(report_id, data.get("base_version"), data.get("title"),
                                                   data.get("note"), data.get("profiles"))
                created = True
            else:
                result, created = self.create_report(workbench, data)
        except (ReportError, ResearchError) as exc:
            self.send_json(exc.status, {"error": str(exc)})
        else:
            self.summary.update(report_id=result["report_id"], version=result["version"],
                                evidence_count=len(result["evidence"]))
            self.send_json(201 if created else 200, with_links(result))

    def create_report(self, workbench: Workbench, data: dict) -> tuple[dict, bool]:
        task_id = data.get("task_id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[a-f0-9]{32}", task_id):
            raise ReportError("请选择要归档的调研任务。", 400)
        if not workbench.report_lock.acquire(blocking=False):
            raise ReportError("另一份研究报告正在生成。", 409)
        try:
            prior = workbench.reports.for_task(task_id)
            if prior:
                return prior, False
            task = workbench.research.get(task_id)
            snapshot = task.snapshot()
            title = report_text(data.get("title"), snapshot["question"][:160], 160)
            note = report_text(data.get("note"), "", 1500, optional=True)
            body, sources = compile_evidence(snapshot, task.evidence_basis)
            extract_profiles(body, workbench.config, workbench.model_lock)
            body.update(title=title, note=note)
            return workbench.reports.create(body, sources)
        finally:
            workbench.report_lock.release()

    def create_research(self) -> None:
        try:
            data = json.loads(self.read_body("application/json", 8192))
            if not isinstance(data, dict):
                raise ValueError()
        except TimeoutError:
            self.send_json(408, {"error": "调研任务提交超时。"})
            return
        except (ValueError, RecursionError):
            self.send_json(400, {"error": "调研任务请求格式不正确。"})
            return
        workbench = self.server.workbench
        if not workbench.lock.acquire(blocking=False):
            self.send_json(409, {"error": "工作台正在更新，请稍后提交。"})
            return
        try:
            scope = workbench.paper_scope(data.get("paper_ids")) or tuple(workbench.corpus.papers)
            result = workbench.research.create(data.get("question"), scope, ResearchLimits.parse(data.get("limits", {})),
                                               workbench.corpus, workbench.config)
        except ResearchError as exc:
            self.send_json(exc.status, {"error": str(exc)})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        else:
            self.summary.update(task_id=result["id"], outcome="queued")
            self.send_json(202, result)
        finally:
            workbench.lock.release()

    def handle_discovery(self, path: str) -> None:
        workbench = self.server.workbench
        discovery = workbench.discovery
        if discovery is None:
            self.send_json(403, {"error": "学术搜索未启用。"})
            return
        try:
            data = json.loads(self.read_body("application/json", 4096))
            if not isinstance(data, dict):
                raise ValueError()
        except TimeoutError:
            self.send_json(408, {"error": "请求上传超时，请重试。"})
            return
        except (ValueError, RecursionError):
            self.send_json(400, {"error": "学术搜索请求格式不正确。"})
            return

        try:
            if path == "/api/discovery/search":
                result = discovery.search(data.get("query"), data.get("english_query", ""),
                                          data.get("source", "both"))
                self.summary["result_count"] = len(result["results"])
                self.summary["sources_failed"] = sum("error" in s for s in result["sources"].values())
            else:
                paper = discovery.lookup(data.get("key"))
                self.summary["source"] = paper.source
                if path == "/api/discovery/lookup":
                    result = paper.public()
                else:
                    result = self.import_open_paper(workbench, discovery, paper)
                    self.summary["outcome"] = "duplicate" if result["duplicate"] else "indexed"
        except DiscoveryError as exc:
            self.send_json(exc.status, {"error": str(exc), "retry_after": exc.retry_after})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        else:
            self.send_json(200, result)

    def import_open_paper(self, workbench: Workbench, discovery: PaperDiscovery, paper: Publication) -> dict:
        if not workbench.lock.acquire(blocking=False):
            raise DiscoveryError("工作台正忙，请稍后入库。", 409)
        try:
            duplicate = workbench.open_duplicate(paper)
        finally:
            workbench.lock.release()
        if duplicate:
            return duplicate

        source, content, final_url = discovery.download(paper, MAX_PDF_SIZE)
        if not workbench.upload_lock.acquire(blocking=False):
            raise DiscoveryError("另一份 PDF 正在导入，请稍后重试。", 409)
        try:
            if not workbench.lock.acquire(blocking=False):
                raise DiscoveryError("工作台正忙，请稍后入库。", 409)
            try:
                duplicate = workbench.open_duplicate(source)
                if duplicate:
                    return duplicate
                filename = source.key.replace(":", "-", 1).replace("/", "-") + ".pdf"
                return workbench.import_pdf(filename, content, open_source=(source, final_url))
            finally:
                workbench.lock.release()
        finally:
            workbench.upload_lock.release()

    def handle_post(self, path: str) -> None:
        try:
            if path == "/api/import":
                name = unquote(self.headers.get("X-PDF-Name", ""), errors="strict")
                content = self.read_body("application/pdf", MAX_PDF_SIZE)
            else:
                limit = 96 * 1024 if path == "/api/text" else 16384
                data = json.loads(self.read_body("application/json", limit))
                if not isinstance(data, dict):
                    raise ValueError
        except TimeoutError:
            self.send_json(408, {"error": "请求上传超时，请重试。"})
            return
        except (ValueError, RecursionError):
            message = "请选择 30 MB 以内的 PDF。" if path == "/api/import" else "请求格式不正确。"
            self.send_json(400, {"error": message})
            return

        workbench = self.server.workbench
        if not workbench.lock.acquire(blocking=False):
            self.send_json(409, {"error": "上一项操作正在处理，请稍候。"})
            return
        try:
            if path == "/api/ask":
                question = data.get("question")
                if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
                    raise ValueError("请输入 1 至 2000 字符的问题。")
                result = workbench.ask(question.strip(), data.get("paper_ids"))
                result["trace"]["request_id"] = self.request_id
                self.summary = ask_summary(result["trace"])
            elif path == "/api/compare":
                focus = data.get("focus", "")
                if not isinstance(focus, str) or len(focus.strip()) > 400:
                    raise ValueError("比较重点最多 400 字符。")
                result = workbench.compare(focus.strip(), data.get("paper_ids"))
                result["trace"]["request_id"] = self.request_id
                self.summary = comparison_summary(result)
            elif path == "/api/connect":
                key = data.get("key", "")
                if not isinstance(key, str) or len(key) > 512:
                    raise ValueError("API Key 格式不正确。")
                workbench.connect(key.strip())
                result = workbench.state()
            elif path == "/api/reset":
                workbench.pipeline.memory.clear()
                workbench.pipeline.last_trace = None
                workbench.turns.clear()
                result = workbench.state()
            elif path == "/api/remove":
                workbench.remove_paper(data.get("paper_id"))
                result = workbench.state()
                self.summary = {"outcome": "archived"}
            else:
                result = (workbench.import_text(data.get("title"), data.get("text")) if path == "/api/text"
                          else workbench.import_pdf(name, content))
                self.summary = {"outcome": "duplicate" if result["duplicate"] else "indexed"}
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        else:
            self.summary["vector_status"] = workbench.corpus.vector_status
            self.send_json(200, result)
        finally:
            workbench.lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="研发证据工作台")
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tokenizer", choices=LEXICAL_TOKENIZERS, default="bigram", help="BM25 中文分词方式")
    parser.add_argument("--parent-child", action="store_true", help="检索较短子块并返回包含它的父块")
    model_mode = parser.add_mutually_exclusive_group()
    model_mode.add_argument("--offline-only", dest="offline_only", action="store_true", default=True,
                            help="禁止连接外部模型（默认）")
    model_mode.add_argument("--allow-external-model", dest="offline_only", action="store_false",
                            help="允许为获准外发的资料连接 DeepSeek")
    parser.add_argument("--ollama-model", metavar="MODEL", help="使用本地 Ollama Agent，例如 qwen3:4b")
    parser.add_argument("--vision-model", metavar="MODEL", help="按需用本地 Ollama 读 PDF 图表，例如 qwen3-vl:2b")
    parser.add_argument("--academic-search", action="store_true", help="启用 arXiv / OpenAlex 搜索与开放 PDF 入库")
    parser.add_argument("--sync-vectors", action="store_true", help="只同步 Qdrant 向量，完成后退出")
    args = parser.parse_args()
    configure_logging()
    try:
        qdrant = QdrantConfig.from_env()
        if args.sync_vectors and qdrant is None:
            parser.error("--sync-vectors 需要先配置 Qdrant 服务。")
        if args.vision_model and not args.sync_vectors:
            validate_ollama_model(args.vision_model, capability="vision")
        discovery = (PaperDiscovery(openalex_key=os.environ.get("OPENALEX_API_KEY", "").strip(),
                                    extra_hosts=tuple(os.environ.get("PAPER_OA_PDF_HOSTS", "").lower().split()))
                     if args.academic_search else None)
        workbench = Workbench(args.paper_dir, tokenizer=args.tokenizer, parent_child=args.parent_child,
                              offline_only=args.offline_only, qdrant=qdrant, vision_model=args.vision_model,
                              discovery=discovery)
        if args.sync_vectors:
            status = workbench.corpus.vector_status
            if status != "ready":
                parser.exit(1, f"向量同步失败：{status}\n")
            print(f"Qdrant 已同步 {workbench.corpus.indexed_chunk_count} 个片段。")
            return
        if args.ollama_model is not None:
            workbench.connect_ollama(args.ollama_model)
        with WorkbenchServer(args.port, workbench) as server:
            print(f"研发证据工作台 · {server.origin}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        print("\n工作台已关闭。")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"启动失败：{exc}\n")


if __name__ == "__main__":
    main()
