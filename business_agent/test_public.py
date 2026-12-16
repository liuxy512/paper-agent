import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
from .public_kb import ingest
from .public_search import PublicSearch
from .store import connect,seed
from .engine import run
from .gateway import Library

class PublicCorpusTest(unittest.TestCase):
    def setUp(self):
        self.db=connect(":memory:")
        self.addCleanup(self.db.close)
        seed(self.db)
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.doc=dict(id="DOE-P1",title="Pump repair",zh="泵维修",kind="技术指南",
                      url="https://www.energy.gov/sample.pdf",category="泵系统",agency="DOE",
                      pages=[[1,"WO-2026-001 retest passed. "+"pump maintenance bearings monitoring. "*12]],
                      pagecount=1,accessed="2026-12-12")
        self.write()
    def write(self):
        (self.folder/"DOE-P1.json").write_text(json.dumps(self.doc),encoding="utf8")
    def test_separate_scope_and_reimport(self):
        for _ in range(2):
            ingest(self.db,self.folder,1)
        result=PublicSearch(self.db).search("泵维修")
        self.assertEqual(result["total"],1)
        self.assertEqual(result["items"][0]["page"],1)
        self.assertFalse(PublicSearch(self.db).search("泵维修",kind="报告摘要")["items"])
        self.assertEqual(run(self.db,Library(),"WO-2026-001")["code"],"NO_TEST")
    def test_reject_bad_link(self):
        self.doc["url"]="https://other.invalid/test.pdf"
        self.write()
        with self.assertRaises(ValueError):
            ingest(self.db,self.folder,1)
        self.assertEqual(PublicSearch(self.db).search("")["total"],0)
    def test_wrong_page(self):
        self.doc["pages"][0][0]=2
        self.write()
        with self.assertRaises(ValueError):
            ingest(self.db,self.folder,1)
        self.assertEqual(PublicSearch(self.db).search("")["total"],0)
