import unittest
from .store import connect, seed, rows, PDF

class StoreTest(unittest.TestCase):
    def test_seed(self):
        db = connect(":memory:")
        self.addCleanup(db.close)
        seed(db)
        with db:
            db.execute("UPDATE orders SET description='保留' WHERE id='WO-2026-001'")
        seed(db)
        self.assertEqual(len(rows(db,"SELECT * FROM equipment")),24)
        docs = rows(db,"SELECT * FROM docs")
        self.assertEqual(len(docs),72)
        self.assertTrue(all((PDF/r["file"]).is_file() for r in docs))
        self.assertEqual(len(rows(db,"SELECT * FROM orders")),14)
        self.assertEqual(rows(db,"SELECT description FROM orders ORDER BY id")[0]["description"],"保留")
        self.assertEqual(rows(db,"SELECT * FROM inspections WHERE wo='WO-2026-001'"),[])
