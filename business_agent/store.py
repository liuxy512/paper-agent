"""Isolated synthetic data. No production connections or changes to source PDFs."""
import hashlib
import sqlite3
import re
from pathlib import Path

import pymupdf

WORK = Path(__file__).resolve().parents[2] / "work"
OUT = WORK / "business-v1"
PDF = WORK / "rd-corpus-v1" / "pdfs"
SCHEMA = """
CREATE TABLE IF NOT EXISTS equipment(device TEXT PRIMARY KEY, project TEXT UNIQUE, title TEXT, kind TEXT, fault TEXT, target TEXT, action TEXT);
CREATE TABLE IF NOT EXISTS docs(file TEXT PRIMARY KEY, project TEXT, category TEXT, digest TEXT);
CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, project TEXT, device TEXT, description TEXT, version TEXT);
CREATE TABLE IF NOT EXISTS repairs(wo TEXT PRIMARY KEY, device TEXT, action TEXT, finished TEXT);
CREATE TABLE IF NOT EXISTS rules(project TEXT, version TEXT, min_recall REAL, max_alarms INTEGER, max_miss REAL, PRIMARY KEY(project,version));
CREATE TABLE IF NOT EXISTS inspections(wo TEXT, device TEXT, mode TEXT, measured TEXT, version TEXT, recall REAL, alarms INTEGER, miss REAL, linked INTEGER);
CREATE TABLE IF NOT EXISTS tasks(task TEXT PRIMARY KEY, wo TEXT, signature TEXT, state TEXT, checkpoint TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS traces(task TEXT, seq INTEGER, payload TEXT, PRIMARY KEY(task,seq));
CREATE TABLE IF NOT EXISTS reviews(task TEXT PRIMARY KEY REFERENCES tasks(task), note TEXT, recorded TEXT);
"""

def connect(path=None):
    if path is None:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "demo.sqlite3"
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    return db

def rows(db, sql, *args):
    return [dict(r) for r in db.execute(sql, args)]

def catalog(db):
    for file in sorted(PDF.glob("*.pdf")):
        project, title, category = file.stem.split("-")
        db.execute("INSERT INTO docs VALUES(?,?,?,?)",
                   (file.name, project, category, hashlib.sha256(file.read_bytes()).hexdigest()))
        if category != "试验记录":
            continue
        with pymupdf.open(file) as doc:
            body = doc[0].get_text()
        kind, fault = body.split("｜")[2].split()
        target = re.search(r"调参数据，(.+?)为正式验证", body)[1]
        with pymupdf.open(PDF / f"{project}-{title}-故障复盘.pdf") as doc:
            action = re.search(r"复盘决定(.+?)，", doc[1].get_text())[1]
        db.execute("INSERT INTO equipment VALUES(?,?,?,?,?,?,?)",
                   ("EQ-"+project, project, title, kind, fault, target, action))
        db.execute("INSERT INTO rules VALUES(?,?,?,?,?)", (project, "v2", 95, 2, 5))
    if db.execute("SELECT count(*) FROM equipment").fetchone()[0] != 24:
        raise ValueError("需要完整的 rd-corpus-v1 演示库")

def sample(db, wo, p, case, i=0):
    """Materialize an input, never an expected decision."""
    eq = rows(db, "SELECT * FROM equipment WHERE project=?", p)[0]
    dev = eq["device"]
    desc = f"{eq['kind']}在{eq['target']}正常运行时误报，申请关单"
    db.execute("INSERT INTO orders VALUES(?,?,?,?,?)", (wo, p, dev, desc, "v3" if case=="no_rule" else "v2"))
    action = "待确认" if case=="action" else eq["action"]
    db.execute("INSERT INTO repairs VALUES(?,?,?,?)", (wo, dev, action, "2026-12-08T11:00:00"))
    if case == "missing":
        return
    record = [wo, dev, eq["target"], "2026-12-09T12:00:00", "v2", 95+i%5, i%3, 5-i%5, 1]
    if case in ("wrong", "multi"):
        record[1] = "EQ-RD24" if p!="RD24" else "EQ-RD01"
    if case == "mode":
        record[2] = "非验收工况"
    if case == "stale":
        record[3] = "2026-12-01T10:00:00"
    if case == "version":
        record[4] = "v1"
    if case in ("low", "multi"):
        record[5], record[7] = 90-i%5, 10+i%5
    if case == "alarms":
        record[6] = 3+i%4
    if case == "blank":
        record[5] = None
    if case == "unlinked":
        record[-1] = 0
    db.execute("INSERT INTO inspections VALUES(?,?,?,?,?,?,?,?,?)", record)
    if case == "conflict":
        record[6] = 7
        db.execute("INSERT INTO inspections VALUES(?,?,?,?,?,?,?,?,?)", record)

DEMOS = ("missing", "good", "low", "wrong", "conflict", "stale", "unlinked", "alarms",
         "mode", "no_rule", "blank", "action", "version", "multi")

def seed(db):
    with db:
        if db.execute("SELECT count(*) FROM equipment").fetchone()[0]:
            return
        catalog(db)
        for i, case in enumerate(DEMOS, 1):
            sample(db, f"WO-2026-{i:03}", f"RD{max(1,i-1):02}", case, i)
