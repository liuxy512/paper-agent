"""Local immutable report versions, evidence, and content-addressed original PDFs."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from pathlib import Path
from uuid import uuid4

from paper_workbench.research_evidence import FIELDS, ReportError, SourceCopy, apply_profile_edits, compare_profiles

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY, task_id TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS versions (
    report_id TEXT NOT NULL REFERENCES reports(id), version INTEGER NOT NULL, title TEXT NOT NULL,
    note TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(report_id, version)
);
CREATE TABLE IF NOT EXISTS documents (
    sha256 TEXT PRIMARY KEY, content BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence (
    id TEXT PRIMARY KEY, sha256 TEXT NOT NULL REFERENCES documents(sha256), paper_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL, page INTEGER NOT NULL, kind TEXT NOT NULL, excerpt TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS version_documents (
    report_id TEXT NOT NULL, version INTEGER NOT NULL, paper_id TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES documents(sha256),
    PRIMARY KEY(report_id, version, paper_id),
    FOREIGN KEY(report_id, version) REFERENCES versions(report_id, version)
);
CREATE TABLE IF NOT EXISTS version_evidence (
    report_id TEXT NOT NULL, version INTEGER NOT NULL, evidence_id TEXT NOT NULL REFERENCES evidence(id),
    PRIMARY KEY(report_id, version, evidence_id),
    FOREIGN KEY(report_id, version) REFERENCES versions(report_id, version)
);
"""


def report_text(value: object, default: str, limit: int, *, optional: bool = False) -> str:
    if value is None:
        return default
    if not isinstance(value, str) or len(value.strip()) > limit or (not optional and not value.strip()):
        raise ReportError(f"请输入有效文本，最多 {limit} 字符。", 400)
    return value.strip() if optional else " ".join(value.split())


class ReportStore:
    def __init__(self, library: Path):
        self.library = library
        self.root = library / ".research-reports"
        self.path = self.root / "reports.sqlite3"

    @contextmanager
    def database(self, *, write: bool = False):
        if self.root.is_symlink() or self.root.resolve().parent != self.library or self.path.is_symlink():
            raise ReportError("报告存储目录无效。", 409)
        if not write and not self.path.is_file():
            yield None
            return
        if write:
            self.root.mkdir(exist_ok=True)
        address = str(self.path) if write else self.path.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(address, uri=not write, timeout=8)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            if write:
                connection.executescript(SCHEMA)
                connection.execute("BEGIN IMMEDIATE")
                with connection:
                    yield connection
            else:
                yield connection

    @staticmethod
    def _latest(db, report_id: str) -> dict | None:
        row = db.execute("SELECT payload FROM versions WHERE report_id = ? ORDER BY version DESC LIMIT 1",
                         (report_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def for_task(self, task_id: str) -> dict | None:
        with self.database() as db:
            if db is None:
                return None
            row = db.execute("SELECT id FROM reports WHERE task_id = ?", (task_id,)).fetchone()
            return self._latest(db, row["id"]) if row else None

    def list(self) -> list[dict]:
        with self.database() as db:
            if db is None:
                return []
            rows = db.execute(
                "SELECT r.id, r.task_id, v.version, v.title, v.created_at FROM reports r JOIN versions v "
                "ON v.report_id = r.id AND v.version = (SELECT MAX(w.version) FROM versions w WHERE w.report_id = r.id) "
                "ORDER BY v.created_at DESC, r.id"
            )
            return [dict(row) for row in rows]

    def versions(self, report_id: str) -> list[dict]:
        with self.database() as db:
            rows = [] if db is None else db.execute(
                "SELECT version,title,note,created_at FROM versions WHERE report_id = ? ORDER BY version DESC",
                (report_id,)).fetchall()
        if not rows:
            raise ReportError("未找到调研报告。", 404)
        return [dict(row) for row in rows]

    def get(self, report_id: str, version: int) -> dict:
        with self.database() as db:
            row = None if db is None else db.execute(
                "SELECT payload FROM versions WHERE report_id = ? AND version = ?", (report_id, version)).fetchone()
        if row is None:
            raise ReportError("未找到该报告版本。", 404)
        return json.loads(row["payload"])

    def source(self, report_id: str, version: int, paper_id: str) -> bytes:
        with self.database() as db:
            row = None if db is None else db.execute(
                "SELECT d.sha256,d.content FROM version_documents v JOIN documents d ON d.sha256 = v.sha256 "
                "WHERE v.report_id = ? AND v.version = ? AND v.paper_id = ?", (report_id, version, paper_id)).fetchone()
        if row is None:
            raise ReportError("该论文不在此版本的引文档案中。", 404)
        if sha256(row["content"]).hexdigest() != row["sha256"]:
            raise ReportError("原文档案的内容哈希不一致。", 409)
        return row["content"]

    @staticmethod
    def _write_version(db, body: dict, report_id: str, version: int) -> dict:
        body.update(schema_version=1, report_id=report_id, version=version,
                    parent_version=version - 1 if version > 1 else None,
                    created_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"))
        body["comparisons"] = compare_profiles(body)
        body["citation_validation"] = {
            "citations": sum(len(row["citations"]) for row in body["findings"]),
            "source_documents": len(body["sources"]),
            "indexed_excerpts": len(body["evidence"]),
        }
        db.execute("INSERT INTO versions VALUES (?,?,?,?,?,?)",
                   (report_id, version, body["title"], body["note"], body["created_at"],
                    json.dumps(body, ensure_ascii=False)))
        db.executemany("INSERT INTO version_documents VALUES (?,?,?,?)",
                       ((report_id, version, row["paper_id"], row["sha256"]) for row in body["sources"]))
        db.executemany("INSERT INTO version_evidence VALUES (?,?,?)",
                       ((report_id, version, row["id"]) for row in body["evidence"]))
        return body

    def create(self, body: dict, sources: dict[str, SourceCopy]) -> tuple[dict, bool]:
        with self.database(write=True) as db:
            old = db.execute("SELECT id FROM reports WHERE task_id = ?", (body["task_id"],)).fetchone()
            if old:
                return self._latest(db, old["id"]), False
            report_id = uuid4().hex
            db.execute("INSERT INTO reports VALUES (?,?)", (report_id, body["task_id"]))
            db.executemany("INSERT OR IGNORE INTO documents VALUES (?,?)",
                           ((source.sha256, source.content) for source in sources.values()))
            db.executemany("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?,?)",
                           ((row["id"], row["source_sha256"], row["paper_id"], row["chunk_id"], row["page"],
                             row["kind"], row["text"]) for row in body["evidence"]))
            return self._write_version(db, body, report_id, 1), True

    def revise(self, report_id: str, base: object, title: object, note: object, updates: object) -> dict:
        if type(base) is not int or base < 1:
            raise ReportError("请提供正在审阅的基础版本。", 400)
        if not self.path.is_file():
            raise ReportError("未找到调研报告。", 404)
        with self.database(write=True) as db:
            current = self._latest(db, report_id)
            if current is None:
                raise ReportError("未找到调研报告。", 404)
            if current["version"] != base:
                raise ReportError("此报告已有更新版本，请刷新后再修订。", 409)
            current["title"] = report_text(title, current["title"], 160)
            current["note"] = report_text(note, "", 1500, optional=True)
            if updates is not None:
                apply_profile_edits(current, updates)
            return self._write_version(db, current, report_id, base + 1)


def source_link(body: dict, row: dict, origin: str = "") -> str:
    return (f"{origin}/api/research/reports/{body['report_id']}/versions/{body['version']}"
            f"/sources/{row['paper_id']}#page={row['page']}")


def with_links(body: dict, origin: str = "") -> dict:
    return {**body, "evidence": [{**row, "pdf_url": source_link(body, row, origin)} for row in body["evidence"]]}


def md_text(value: str) -> str:
    return re.sub(r"([\\\[\]\|*_~])", r"\\\1", escape(value, quote=False)).replace("\r", "")


def report_markdown(body: dict, origin: str) -> bytes:
    refs = {item["id"]: item for item in body["evidence"]}
    names = {item["paper_id"]: item["filename"] for item in body["sources"]}

    def cite(key):
        item = refs[key]
        return f"[{item['label']}]({source_link(body, item, origin)})"

    lines = [f"# {md_text(body['title'])}", "",
             f"版本 v{body['version']} · {body['created_at']}", "", md_text(body["question"]), ""]
    if body["note"]:
        lines.extend(["## 修订说明", "", md_text(body["note"]), ""])
    lines.extend(["## 调研结果", ""])
    for item in body["findings"]:
        answer = item["answer"]
        for chunk in item["citations"]:
            answer = answer.replace(f"[{chunk}]", "")
        links = " ".join(cite(key) for key in item["citations"].values())
        lines.extend([f"### {md_text(item['question'])}", "", f"{md_text(answer.strip())} {links}", ""])
    if body["gaps"]:
        lines.extend(["## 证据缺口", ""])
        lines.extend(f"- {md_text(gap['question'])} · {md_text(gap['reason'])}" for gap in body["gaps"])
        lines.append("")
    lines.extend(["## 跨论文实验口径", "",
                  "| 论文 | " + " | ".join(FIELDS.values()) + " |",
                  "| --- | " + " | ".join(["---"] * len(FIELDS)) + " |"])
    for profile in body["profiles"]:
        fields = profile["fields"]
        cells = ["缺证" if key not in fields else
                 md_text(fields[key]["value"]).replace("\n", " ") + " " + cite(fields[key]["evidence_id"])
                 for key in FIELDS]
        lines.append("| " + " | ".join([md_text(names[profile["paper_id"]]), *cells]) + " |")
    lines.append("")
    for pair in body["comparisons"]:
        left, right = (md_text(names[key]) for key in pair["papers"])
        lines.append(f"- {left} / {right} · {md_text(pair['reason'])}")
        if pair["difference"] is not None:
            unit = "个百分点" if pair["unit"] == "%" else pair["unit"]
            lines.append(f"  左减右 {pair['difference']} {md_text(unit or '')}")
    lines.extend(["", "## 证据摘录", ""])
    for item in body["evidence"]:
        lines.append(f"### {cite(item['id'])} {md_text(item['source_file'])} · PDF 第 {item['page']} 页")
        lines.append("")
        lines.extend("> " + md_text(line) for line in item["text"].splitlines())
        lines.append("")
    return ("\n".join(lines) + "\n").encode("utf-8")
