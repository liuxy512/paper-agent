import json
import unittest
from unittest.mock import patch
from .store import connect,seed,rows
from .gateway import Library
from .engine import run,Interrupted

class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Library()

    def setUp(self):
        self.db=connect(":memory:")
        self.addCleanup(self.db.close)
        seed(self.db)

    def execute(self,order,actions,**kwargs):
        actions=iter(actions)
        def choose(model,obs,choices,timeout):
            step=next(actions)
            if callable(step):
                step=step(obs,choices)
            return json.dumps(step if isinstance(step,dict) else {"action":step}),50,8
        with patch("business_agent.agent_loop.choose",side_effect=choose):
            return run(self.db,self.lib,"WO-2026-%03d"%order,model="test",**kwargs)

    def test_observation_controls_policy(self):
        def after(obs,choices):
            self.assertNotIn("get_inspection",choices)
            if obs["已查记录"]["get_inspection"]:
                self.assertIn("finish",choices)
                self.assertNotIn("find_inspection",choices)
                return "finish"
            self.assertNotIn("finish",choices)
            self.assertIn("find_inspection",choices)
            return "find_inspection"
        prefix=["get_work_order","get_inspection",after]
        r=self.execute(4,prefix)
        self.assertEqual(r["code"],"DEVICE")
        self.assertEqual(r["evidence"],{})
        r=self.execute(1,[*prefix,"get_equipment","finish"])
        self.assertEqual(r["code"],"NO_TEST")
        self.assertIn("find_inspection",r["data"])

    def test_stop_and_tools_are_checked(self):
        r=self.execute(2,["finish","delete_order",{"action":"get_rules","wo":"other"},"get_rules","get_rules","get_rules","get_rules"])
        self.assertEqual(r["code"],"INVALID_ACTION")
        self.assertEqual(r["trace"][0]["status"],"finish_blocked")
        self.assertEqual(sum(t["tool"]=="get_rules" for t in r["trace"]),1)
        self.assertEqual(len(rows(self.db,"select * from orders")),14)

    def test_budget_and_model_failure(self):
        with patch("business_agent.agent_loop.MAX_ROUNDS",1):
            self.assertEqual(self.execute(2,["get_rules"])["code"],"AGENT_BUDGET")
        with patch("business_agent.agent_loop.choose",side_effect=TimeoutError):
            r=run(self.db,self.lib,"WO-2026-002",model="test")
            self.assertEqual(r["code"],"MODEL_UNAVAILABLE")
            self.assertFalse(r["data"])

    def test_resume_and_guarded_approval(self):
        with self.assertRaises(Interrupted):
            self.execute(7,["get_inspection"],task="resume",interrupt_after=2)
        r=self.execute(7,["find_inspection","get_work_order","get_repair","get_equipment","get_rules",
                        "search_knowledge:gap","search_knowledge:action","search_knowledge:cause",
                        "search_knowledge:baseline","finish"],task="resume")
        self.assertEqual(r["code"],"OK")
        self.assertEqual(sum(t["tool"]=="get_inspection" for t in r["trace"]),1)
        self.assertEqual(r["rounds"],11)
        self.assertEqual(r,self.execute(7,[],task="resume"))
        with self.assertRaises(ValueError):
            self.execute(7,[],task="resume",goal="new")

    def test_public_data_never_replaces_missing_report(self):
        with patch("business_agent.public_search.PublicSearch.search",return_value={
            "route":"test","items":[{"id":"x","zh":"复测通过"}]}):
            r=self.execute(1,["get_work_order","get_equipment","get_inspection","find_inspection",
                          "finish",{"action":"search_public","query":"轴承振动"},"finish"],diagnose=True)
        self.assertEqual(r["code"],"NO_TEST")
        self.assertEqual(r["public"][0]["query"],"轴承振动")
