import unittest
from .gateway import Library, Session, FIELDS, QUERIES
from .store import connect, seed
from .rules import verify

class RuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Library()

    def setUp(self):
        self.db=connect(":memory:")
        self.addCleanup(self.db.close)
        seed(self.db)

    def read(self,i):
        s=Session(self.db,self.lib,f"WO-2026-{i:03}")
        s.connect()
        try:
            d={name:s.read(name) for name in QUERIES if name!="find_inspection"}
            if not d["get_inspection"]:
                d["get_inspection"]=s.read("find_inspection")
            return d,{k:s.read("search_knowledge",field=k,retry=False,local=False) for k in FIELDS}
        finally:
            s.disconnect()

    def test_decisions(self):
        for i,code in enumerate("NO_TEST OK LIMIT DEVICE CONFLICT STALE OK LIMIT SCOPE RULE FIELD ACTION SCOPE DEVICE".split(),1):
            with self.subTest(i=i):
                self.assertEqual(verify(*self.read(i))["code"],code)

    def test_limits(self):
        d,e=self.read(2)
        t=d["get_inspection"][0]
        t.update(recall=95,miss=5,alarms=2)
        self.assertEqual(verify(d,e)["status"],"pass")
        for k,v in (("alarms",-1),("recall",float("nan")),("recall",98),("measured","bad")):
            with self.subTest(k=k):
                old=t[k]
                t[k]=v
                self.assertEqual(verify(d,e)["status"],"review")
                t[k]=old
        self.assertEqual(verify(d,{})["code"],"EVIDENCE")
