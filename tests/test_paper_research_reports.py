"""Phase 3 tests with labeled local fixtures. Live Qwen is exercised separately."""
import sqlite3
import unittest
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import patch
from uuid import uuid4

import pymupdf

from paper_corpus import PdfCorpus
from paper_research import RESEARCH_MODEL
from paper_workbench.research_evidence import (
    ReportError, apply_profile_edits, compare_profiles, compile_evidence, extract_profiles,
)
from paper_workbench.research_reports import ReportStore, report_markdown, with_links


def write_pdf(path, text):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(35, 45, 550, 720), text)
        doc.save(path)


class ResearchReportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        for filename, value in (("left.pdf", "91%"), ("right.pdf", "88%")):
            write_pdf(self.path / filename,
                     "Bearing diagnosis used Dataset Atlas at constant speed with a fixed split. "
                     f"Classification accuracy was {value} (test-set average).")
        self.corpus = PdfCorpus(self.path)
        self.task_id = uuid4().hex
        self.steps = []
        for index, item in enumerate(self.corpus.chunks, 1):
            self.steps.append({
                "id": index, "status": "completed", "question": "What was the reported classification accuracy?",
                "paper_id": item.paper_id, "answer": f"{'91%' if item.source_file == 'left.pdf' else '88%'} [{item.chunk_id}]",
                "evidence": [{"paper_id": item.paper_id, "page": item.page, "chunk_id": item.chunk_id,
                              "kind": item.kind, "source_file": item.source_file, "text": item.text}],
                "trace": {"cited_ids": [item.chunk_id], "scope_paper_ids": [item.paper_id],
                          "tool_calls": [{"name": "read_page", "chunk_ids": [item.chunk_id], "error": None}]},
            })
        self.task = {"id": self.task_id, "status": "completed", "question": "Compare accuracy",
                     "paper_ids": list(self.corpus.papers), "steps": self.steps}
        self.basis = self.corpus.evidence_basis({item.chunk_id for item in self.corpus.chunks})

    def body(self):
        body, sources = compile_evidence(self.task, self.basis)
        body.update(title="Bearing comparison", note="", profiles=[
            {"paper_id": source["paper_id"], "fields": {}, "notice": None} for source in body["sources"]
        ])
        return body, sources

    def fill_profiles(self, body):
        rows = []
        for item in body["evidence"]:
            fields = {"task": "Bearing diagnosis", "dataset": "Dataset Atlas", "setting": "constant speed",
                      "protocol": "fixed split", "metric": "Classification accuracy", "unit": "%",
                      "aggregation": "test-set average", "value": "91%" if item["source_file"] == "left.pdf" else "88%"}
            rows.append({"paper_id": item["paper_id"],
                         "fields": {k: {"value": v, "evidence_id": item["id"]} for k, v in fields.items()}})
        apply_profile_edits(body, rows)

    def test_compare_measured_values_only_when_basis_is_complete(self):
        body, _ = self.body()
        self.assertEqual(compare_profiles(body)[0]["status"], "insufficient_evidence")
        self.fill_profiles(body)
        pair = compare_profiles(body)[0]
        self.assertEqual((pair["status"], pair["difference"], pair["unit"]), ("comparable", "3", "%"))
        body["profiles"][1]["fields"]["protocol"]["value"] = "random split"
        pair = compare_profiles(body)[0]
        self.assertEqual((pair["status"], pair["difference"]), ("different_conditions", None))
        del body["profiles"][1]["fields"]["aggregation"]
        pair = compare_profiles(body)[0]
        self.assertEqual((pair["status"], pair["difference"]), ("insufficient_evidence", None))
        self.assertIn("protocol", pair["different_fields"])

    def test_signed_pdf_value_with_unicode_minus_can_be_compared(self):
        body, _ = self.body()
        self.fill_profiles(body)
        body["evidence"][0]["text"] = body["evidence"][0]["text"].replace("91%", "−91%")
        body["profiles"][0]["fields"]["value"]["value"] = "−91%"
        self.assertEqual(compare_profiles(body)[0]["difference"], "-179")

    def test_pairs_require_value_linked_to_metric_not_just_a_number(self):
        body, _ = self.body()
        self.fill_profiles(body)
        body["evidence"][1]["text"] = "Classification accuracy was unreported. CPU usage reached 88%."
        pair = compare_profiles(body)[0]
        self.assertEqual((pair["status"], pair["difference"]), ("insufficient_evidence", None))

    def test_extraction_leaves_unrelated_value_and_metric_unset(self):
        body, _ = self.body()
        body["evidence"][0]["text"] = "Classification accuracy was unreported. CPU usage reached 88%."
        body["findings"][0]["answer"] = body["findings"][0]["answer"].replace("91%", "88%")
        proposed = {"value": "88%", "unit": "%", "metric": "Classification accuracy"}
        with patch("paper_workbench.research_evidence.propose_fields", return_value=proposed):
            extract_profiles(body, {"model": RESEARCH_MODEL}, Lock())
        self.assertEqual(body["profiles"][0]["fields"], {})
        self.assertIn("指标和单位", body["profiles"][0]["notice"])
        self.assertEqual(body["profiles"][1]["fields"]["value"]["value"], "88%")

    def test_wrong_page_excerpt_or_unretrieved_id_is_rejected(self):
        for change in ("page", "text", "tool"):
            edited = deepcopy(self.task)
            first = edited["steps"][0]
            if change == "page":
                first["evidence"][0]["page"] = 4
            elif change == "text":
                first["evidence"][0]["text"] += " fabricated"
            else:
                first["trace"]["tool_calls"][0]["chunk_ids"] = []
            with self.subTest(change=change), self.assertRaises(ReportError):
                compile_evidence(edited, self.basis)

    def test_unprinted_answer_value_is_left_as_a_gap(self):
        edited = deepcopy(self.task)
        edited["steps"][0]["answer"] = edited["steps"][0]["answer"].replace("91%", "99%")
        body, _ = compile_evidence(edited, self.basis)
        self.assertEqual(len(body["findings"]), 1)
        self.assertEqual(len(body["sources"]), 1)
        self.assertIn("未出现在所引原文", body["gaps"][0]["reason"])

    def test_source_change_before_generation_is_rejected(self):
        original = self.path / "left.pdf"
        original.rename(self.path / "moved.pdf")
        with self.assertRaises(ReportError) as denied:
            compile_evidence(self.task, self.basis)
        self.assertEqual(denied.exception.status, 409)

    def test_citation_recheck_rejects_an_excerpt_absent_from_archived_pdf(self):
        basis = deepcopy(self.basis)
        changed = replace(basis.chunks[0], text=basis.chunks[0].text + "This sentence was never printed.")
        basis = replace(basis, chunks=(changed, *basis.chunks[1:]))
        edited = deepcopy(self.task)
        edited["steps"][0]["evidence"][0]["text"] = changed.text
        with self.assertRaisesRegex(ReportError, "重新提取"):
            compile_evidence(edited, basis)

    def test_immutable_versions_and_frozen_page_after_restart(self):
        body, sources = self.body()
        store = ReportStore(self.path)
        first, created = store.create(body, sources)
        self.assertTrue(created)
        report_id = first["report_id"]
        revised = store.revise(report_id, 1, "Reviewed", "Checked page 1", None)
        self.assertEqual((revised["version"], revised["parent_version"]), (2, 1))
        with self.assertRaises(ReportError) as stale:
            store.revise(report_id, 1, "Stale", "", None)
        self.assertEqual(stale.exception.status, 409)
        repeated, created = store.create(body, sources)
        self.assertFalse(created)
        self.assertEqual(repeated["version"], 2)
        pdf = first["sources"][0]
        (self.path / pdf["filename"]).rename(self.path / "saved.pdf")
        reopened = ReportStore(self.path)
        self.assertEqual(reopened.get(report_id, 1)["title"], "Bearing comparison")
        self.assertEqual([v["version"] for v in reopened.versions(report_id)], [2, 1])
        self.assertEqual(reopened.source(report_id, 2, pdf["paper_id"]), sources[pdf["paper_id"]].content)
        with self.assertRaises(ReportError):
            reopened.source(report_id, 2, "pdf-aaaaaaaaaaaa")
        with closing(sqlite3.connect(reopened.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0], 2)
        origin = "http://127.0.0.1:8765"
        link = with_links(revised, origin)["evidence"][0]["pdf_url"]
        self.assertTrue(link.endswith("#page=1"))
        self.assertIn(link.encode("utf-8"), report_markdown(revised, origin))

    def test_forged_value_and_cross_paper_edits_leave_no_version(self):
        body, sources = self.body()
        store = ReportStore(self.path)
        report, _ = store.create(body, sources)
        paper, other = body["evidence"]
        attempts = [("99%", paper["id"]), ("88%", other["id"])]
        for value, evidence_id in attempts:
            with self.assertRaises(ReportError):
                store.revise(report["report_id"], 1, "changed", "", [{"paper_id": paper["paper_id"], "fields": {
                    "value": {"value": value, "evidence_id": evidence_id}}}])
        self.assertEqual(len(store.versions(report["report_id"])), 1)
