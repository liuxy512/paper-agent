import unittest
from pathlib import Path
from unittest.mock import patch

from paper_qdrant import INDEX_FILTER, QdrantConfig, QdrantError, QdrantIndex


class QdrantTests(unittest.TestCase):
    def setUp(self):
        self.index = QdrantIndex(QdrantConfig("http://127.0.0.1:6333", "rd-test", "test-key"), Path("."), ())

    def test_remote_requires_https_and_credentials(self):
        with self.assertRaises(ValueError):
            QdrantConfig("http://vectors.company.invalid", "rd-test", "test-key")
        with self.assertRaises(ValueError):
            QdrantConfig("https://vectors.company.invalid", "rd-test", "")

    def test_query_filters_scope_and_ignores_unknown_ids(self):
        self.index.status = "ready"
        self.index.ids = ("allowed", "out-of-scope")
        self.index.positions = {identifier: offset for offset, identifier in enumerate(self.index.ids)}
        with patch.object(self.index, "encode", return_value=[[.1]]), patch.object(
            self.index, "request", return_value={"points": [{"id": "unexpected"}, {"id": "out-of-scope"}, {"id": "allowed"}]}
        ) as request:
            self.assertEqual(self.index.ranked("question", {0}, 5), [0])
        body = request.call_args.args[2]
        self.assertEqual(body["filter"]["must"], [INDEX_FILTER, {"has_id": ["allowed"]}])
        self.assertNotIn("question", str(body))

    def test_failed_request_degrades_and_can_retry(self):
        with patch.object(self.index, "sync", side_effect=QdrantError(403)) as sync:
            self.index.prepare()
            self.index.prepare()
            self.assertEqual(self.index.status, "authorization_error")
            sync.assert_called_once()
        self.index.retry_after = 0
        with patch.object(self.index, "sync"):
            self.index.prepare()
        self.assertEqual(self.index.status, "ready")


if __name__ == "__main__":
    unittest.main()
