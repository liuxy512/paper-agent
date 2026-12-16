import unittest
import json
from .gateway import Library, Session, FIELDS
from .store import connect, seed, sample, PDF

class GatewayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Library()

    def setUp(self):
        self.db=connect(":memory:")
        self.addCleanup(self.db.close)
        seed(self.db)

    def test_scope(self):
        s=Session(self.db,self.lib,"WO-2026-002")
        s.connect()
        self.addCleanup(s.disconnect)
        self.assertEqual(len(s.list_tools()),8)
        self.assertEqual(s.read("get_equipment")[0]["title"],"岚桥")
        with self.assertRaises(RuntimeError):
            s.call_tool_result("get_equipment",{"wo":"WO-2026-001"})
        self.db.execute("DELETE FROM docs WHERE project='RD01' AND category='故障复盘'")
        for retry in (False,True):
            self.assertIsNone(s.read("search_knowledge",field="action",local=False,retry=retry))

    def test_gold_pages(self):
        labels=json.loads((PDF.parent/"cases.json").read_text(encoding="utf8"))
        for i in range(24):
            wo=str(i)
            sample(self.db,wo,f"RD{i+1:02}","good")
            for field,k in zip(FIELDS,(1,3,4,5)):
                a=self.lib.search(self.db,wo,field)
                gold=labels[i*6+k]
                self.assertEqual((a["file"],a["page"]),(gold["paper"],gold["page"]))
                self.assertIn(gold["anchor"],a["quote"])
