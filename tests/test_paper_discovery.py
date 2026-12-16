"""Offline regressions for scholarly lookup, provenance, routing and incremental import."""
import json
import tempfile
import unittest
from hashlib import sha256
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pymupdf

from paper_discovery import (
    DiscoveryError, PaperDiscovery, RateGate, RestrictedRedirect, academic_queries, allowed_url,
)
from paper_mcp import PaperMCPClient
from paper_workbench.__main__ import Workbench, WorkbenchServer

ARXIV_KEY = "arxiv:2312.01234v2"
OPENALEX_KEY = "openalex:W12345"
PDF_URL = "https://journals.plos.org/test/open.pdf"
ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2312.01234v2</id><title>Bearing experiments</title>
<published>2023-12-01</published><arxiv:doi>10.1234/paper</arxiv:doi></entry></feed>"""


def pdf_bytes(text):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 50), text)
        return doc.tobytes()


def openalex_work(*locations):
    return {"id": "https://openalex.org/W12345", "doi": "https://doi.org/10.1234/paper",
            "title": "Bearing experiments", "publication_year": 2023, "locations": list(locations)}


class FixtureTransport:
    """Fixed provider responses for local regression tests only."""
    def __init__(self, content, *, locations=None, license_html=None):
        self.requests = []
        self.content = content
        locations = [{"is_oa": True, "pdf_url": PDF_URL, "license": "cc-by"}] if locations is None else locations
        self.work = openalex_work(*locations)
        self.license_html = license_html or (
            b'<div class="abs-license"><a href="https://creativecommons.org/licenses/by/4.0/">license</a></div>')

    def fetch(self, url, **options):
        self.requests.append((url, options))
        parsed = urlsplit(url)
        if parsed.path == "/api/query":
            return ATOM, url
        if parsed.path == "/works":
            return json.dumps({"results": [self.work]}).encode(), url
        if parsed.path == "/works/W12345":
            return json.dumps(self.work).encode(), url
        if parsed.path.startswith("/abs/"):
            return self.license_html, url
        return self.content, url


class DiscoveryTests(unittest.TestCase):
    def test_query_rewrite_is_editable_and_search_merges_doi(self):
        self.assertEqual(academic_queries("滚动轴承故障诊断"), ("滚动轴承故障诊断", "rolling bearing fault diagnosis"))
        self.assertEqual(academic_queries("滚动轴承", "roller bearings")[1], "roller bearings")
        wire = FixtureTransport(b"")
        result = PaperDiscovery(wire).search("轴承故障诊断")
        self.assertEqual({key: row["count"] for key, row in result["sources"].items()}, {"arxiv": 1, "openalex": 1})
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["key"], OPENALEX_KEY)
        self.assertEqual({x["key"] for x in result["results"][0]["editions"]}, {ARXIV_KEY, OPENALEX_KEY})
        terms = parse_qs(urlsplit(wire.requests[0][0]).query)["search_query"][0]
        self.assertEqual(terms, "all:bearing AND all:fault AND all:diagnosis")

    def test_provider_failure_keeps_other_results(self):
        wire = FixtureTransport(b"")
        fetch = wire.fetch

        def timed_out(url, **kw):
            if kw["source"] == "arxiv":
                raise DiscoveryError("rate limit", 429, 7)
            return fetch(url, **kw)

        with patch.object(wire, "fetch", side_effect=timed_out):
            result = PaperDiscovery(wire).search("bearing")
        self.assertEqual(result["sources"]["arxiv"]["retry_after"], 7)
        self.assertEqual(result["results"][0]["key"], OPENALEX_KEY)

    def test_rate_limit_wait_is_preserved_before_next_request(self):
        gate = RateGate(0)
        callback = Mock(side_effect=DiscoveryError("rate", 429, 8))
        with self.assertRaises(DiscoveryError):
            gate.run(callback)
        with self.assertRaises(DiscoveryError) as blocked:
            gate.run(callback)
        self.assertEqual(blocked.exception.status, 429)
        callback.assert_called_once()

    def test_download_requires_same_oa_location_with_approved_https_host(self):
        wire = FixtureTransport(b"", locations=[
            {"is_oa": True, "pdf_url": PDF_URL, "license": None},
            {"is_oa": False, "pdf_url": PDF_URL, "license": "cc-by"},
            {"is_oa": True, "pdf_url": "https://127.0.0.1/secret", "license": "cc-by"},
        ])
        client = PaperDiscovery(wire)
        with self.assertRaises(DiscoveryError) as denied:
            client.download(client.lookup(OPENALEX_KEY), 4096)
        self.assertEqual(denied.exception.status, 422)
        self.assertEqual(len(wire.requests), 1)

    def test_input_and_redirect_cannot_choose_host(self):
        wire = FixtureTransport(b"")
        for url in ("http://journals.plos.org/a", "https://journals.plos.org:80/a",
                    "https://journals.plos.org@localhost/a", "https://journals.plos.org\\@localhost/a",
                    "https://localhost/a", "https://journals.plos.org/a#fragment"):
            self.assertFalse(allowed_url(url, frozenset({"journals.plos.org"})), url)
        with self.assertRaises(DiscoveryError):
            PaperDiscovery(wire).lookup("https://localhost/abc")
        self.assertEqual(wire.requests, [])
        with self.assertRaises(DiscoveryError):
            RestrictedRedirect(frozenset({"journals.plos.org"})).redirect_request(
                None, None, 302, "", {}, "https://127.0.0.1/private")

    def test_arxiv_checks_version_license_and_refuses_non_pdf(self):
        denial = (b'<a rel="license" href="https://creativecommons.org/licenses/by/4.0/">outside</a>'
                  b'<div class="abs-license"><a href="https://arxiv.org/licenses/nonexclusive-distrib/1.0/">'
                  b'license</a></div>')
        client = PaperDiscovery(FixtureTransport(b"", license_html=denial))
        with self.assertRaises(DiscoveryError) as exc:
            client.download(client.lookup(ARXIV_KEY), 4096)
        self.assertEqual(exc.exception.status, 422)
        client = PaperDiscovery(FixtureTransport(b"<html>PDF login</html>"))
        with self.assertRaises(DiscoveryError):
            client.download(client.lookup(ARXIV_KEY), 4096)
        wire = FixtureTransport(pdf_bytes("bearing vibration"))
        client = PaperDiscovery(wire)
        paper, content, url = client.download(client.lookup(ARXIV_KEY), 4096)
        self.assertEqual(paper.license, "cc-by")
        self.assertEqual(url, "https://arxiv.org/pdf/2312.01234v2")
        self.assertIn(b"%PDF-", content[:8])


class DiscoveryWorkbenchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.content = pdf_bytes("Bearing experiments measured vibration under variable load.")
        self.transport = FixtureTransport(self.content)
        self.bench = Workbench(self.folder, offline_only=True, discovery=PaperDiscovery(self.transport))
        server = WorkbenchServer(0, self.bench)
        self.server = server
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

    def request(self, path, payload):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.request("POST", path, body=json.dumps(payload),
                               headers={"Origin": self.server.origin, "Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_search_import_cross_provider_dedup_and_restart(self):
        status, search = self.request("/api/discovery/search", {"query": "bearing"})
        self.assertEqual(status, 200)
        self.assertEqual(len(search["results"]), 1)
        status, first = self.request("/api/discovery/import", {"key": OPENALEX_KEY})
        self.assertEqual(status, 200)
        self.assertFalse(first["duplicate"])
        self.assertEqual(first["provenance"]["sha256"], sha256(self.content).hexdigest())
        self.assertEqual(first["provenance"]["publication"]["license"], "cc-by")
        status, same = self.request("/api/discovery/import", {"key": ARXIV_KEY})
        self.assertEqual(status, 200)
        self.assertTrue(same["duplicate"])
        self.assertEqual(same["paper_id"], first["paper_id"])
        self.assertEqual(sum(url == PDF_URL for url, _ in self.transport.requests), 1)
        self.assertEqual(len(list(self.folder.glob("*.pdf"))), 1)
        restarted = Workbench(self.folder, offline_only=True, discovery=self.bench.discovery)
        original = restarted.open_duplicate(restarted.discovery.lookup(OPENALEX_KEY))
        self.assertEqual(original["paper_id"], first["paper_id"])
        self.assertTrue(restarted.ask("variable load", [first["paper_id"]])["evidence"])

    def test_invalid_pdf_keeps_local_library_and_records_clean(self):
        self.transport.content = b"%PDF-1.4\nthis is not a PDF"
        status, _ = self.request("/api/discovery/import", {"key": OPENALEX_KEY})
        self.assertEqual(status, 400)
        self.assertFalse(list(self.folder.glob("*.pdf")))
        self.assertFalse((self.folder / ".open-papers").exists())

    def test_mcp_search_is_opt_in(self):
        with PaperMCPClient(self.bench.corpus, ()) as client:
            names = {tool.tool_name for tool in client.list_tools()}
        self.assertNotIn("search_academic_papers", names)
        with PaperMCPClient(self.bench.corpus, (), discovery=self.bench.discovery) as client:
            names = {tool.tool_name for tool in client.list_tools()}
            self.assertIn("search_academic_papers", names)
            reply, evidence = client.call_paper_tool("get_academic_paper", {"key": OPENALEX_KEY})
        self.assertEqual(reply["key"], OPENALEX_KEY)
        self.assertEqual(evidence, ())

    def test_index_only_reopens_new_pdf_and_invalidates_replaced_files(self):
        self.bench.import_pdf("one.pdf", pdf_bytes("Original bearing results."))
        opened = []
        real_open = pymupdf.open

        def observe(file, *args, **kwargs):
            opened.append(Path(file).name)
            return real_open(file, *args, **kwargs)

        pdf_two = pdf_bytes("Additional calibrated measurements.")
        with patch("pymupdf.open", side_effect=observe):
            self.bench.import_pdf("two.pdf", pdf_two)
        self.assertEqual(opened, ["two.pdf"])
        self.assertTrue(self.bench.corpus.retrieve_chunks("original bearing", ()))
        (self.folder / "one.pdf").write_bytes(pdf_bytes("Corrected bearing values."))
        opened.clear()
        pdf_three = pdf_bytes("Final measurements using vibration.")
        with patch("pymupdf.open", side_effect=observe):
            self.bench.import_pdf("three.pdf", pdf_three)
        self.assertCountEqual(opened, ["one.pdf", "three.pdf"])

    def test_search_workbench_endpoint_disabled_keeps_ordinary_offline_ask(self):
        self.bench.discovery = None
        self.assertEqual(self.request("/api/discovery/search", {"query": "bearing"})[0], 403)
        self.assertEqual(self.request("/api/ask", {"question": "bearing"})[0], 200)
