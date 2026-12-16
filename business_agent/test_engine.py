import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from .store import seed,connect,rows
from .gateway import Library
from .engine import run,Interrupted,annotate

class RecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Library()
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"test.db"
        self.db=connect(self.path)
        self.addCleanup(self.db.close)
        seed(self.db)

    def test_retry(self):
        for fault,status,event in (("timeout","pass","TimeoutError"),("retrieval","pass","fallback_bm25"),
                                   ("outage","review","TimeoutError")):
            r=run(self.db,self.lib,"WO-2026-002",fault=fault)
            self.assertEqual(r["status"],status)
            self.assertEqual(sum(t["status"]==event for t in r["trace"]),dict(timeout=1,retrieval=4,outage=3)[fault])
        self.assertEqual(run(self.db,self.lib,"WO-2026-007")["status"],"pass")
        self.assertEqual(run(self.db,self.lib,"WO-2026-001")["code"],"NO_TEST")
        with patch("urllib.request.urlopen",side_effect=TimeoutError):
            self.assertEqual(run(self.db,self.lib,"WO-2026-002",model="stub")["code"],"MODEL_UNAVAILABLE")

    def test_checkpoint(self):
        with self.assertRaises(Interrupted):
            run(self.db,self.lib,"WO-2026-001","same",interrupt_after=3)
        self.db.close()
        db=connect(self.path)
        self.addCleanup(db.close)
        r=run(db,self.lib,"WO-2026-001","same")
        self.assertEqual(sum(x["tool"]=="get_repair" for x in r["trace"]),1)
        self.assertEqual(r,run(db,self.lib,"WO-2026-001","same"))
        self.assertEqual(len(rows(db,"SELECT * FROM reviews")),1)
        self.assertEqual(annotate(db,"same","已退回")["review"]["note"],"已退回")
        with self.assertRaises(ValueError):
            run(db,self.lib,"WO-2026-002","same")

    def test_changed(self):
        with self.assertRaises(Interrupted):
            run(self.db,self.lib,"WO-2026-002","a",interrupt_after=5)
        self.db.execute("DELETE FROM inspections WHERE wo='WO-2026-002'")
        r=run(self.db,self.lib,"WO-2026-002","a")
        self.assertEqual(r["status"],"missing")
        self.assertIn("source_changed",[t["status"] for t in r["trace"]])
