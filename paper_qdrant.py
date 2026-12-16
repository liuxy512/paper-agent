"""Server-side vector index. PDFs and citation text stay with the workbench."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import UUID

from paper_vectors import E5Encoder

INDEX_VERSION = "paper-workbench-e5-v1"
INDEX_FILTER = {"key": "index", "match": {"value": INDEX_VERSION}}


@dataclass(frozen=True)
class QdrantConfig:
    url: str
    collection: str
    api_key: str = field(repr=False)

    def __post_init__(self):
        url = urlsplit(self.url)
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not url.hostname or url.username or url.password or url.query or url.fragment
                or url.path not in ("", "/") or not (url.scheme == "https" or (url.scheme == "http" and loopback))):
            raise ValueError("Qdrant 需要 HTTPS 地址，回环地址可使用 HTTP。")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.collection):
            raise ValueError("请用 PAPER_QDRANT_COLLECTION 指定此知识库专用的集合名。")
        if not self.api_key.strip():
            raise ValueError("请用 PAPER_QDRANT_API_KEY 配置 Qdrant 凭据。")

    @classmethod
    def from_env(cls) -> QdrantConfig | None:
        url = os.environ.get("PAPER_QDRANT_URL", "").strip()
        if not url:
            return None
        return cls(url, os.environ.get("PAPER_QDRANT_COLLECTION", "").strip(),
                   os.environ.get("PAPER_QDRANT_API_KEY", "").strip())


class QdrantError(Exception):
    def __init__(self, status: int | None = None):
        super().__init__("Qdrant 请求失败")
        self.status = status


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class QdrantIndex:
    def __init__(self, config: QdrantConfig, model_dir: Path, chunks: tuple):
        self.config = config
        self.model_dir = model_dir
        self.chunks = chunks
        self.opener = build_opener(ProxyHandler({}), NoRedirects())
        self.encoder = None
        self.ids: tuple[str, ...] = ()
        self.positions: dict[str, int] = {}
        self.status = "pending"
        self.retry_after = 0.0

    def request(self, method: str, suffix: str = "", data: dict | None = None):
        endpoint = f"{self.config.url.rstrip('/')}/collections/{self.config.collection}{suffix}"
        payload = json.dumps(data, allow_nan=False).encode() if data is not None else None
        request = Request(endpoint, payload, {"api-key": self.config.api_key, "Content-Type": "application/json"},
                          method=method)
        try:
            with self.opener.open(request, timeout=5) as response:
                return json.load(response)["result"]
        except HTTPError as exc:
            with exc:
                raise QdrantError(exc.code) from None
        except (URLError, OSError, ValueError, TypeError, KeyError):
            raise QdrantError() from None

    def encode(self, batch: list[str]):
        if self.encoder is None:
            self.encoder = E5Encoder(self.model_dir)
        return self.encoder.encode(batch).tolist()

    def point_ids(self) -> tuple[str, ...]:
        model = sha256(INDEX_VERSION.encode())
        for name in ("model.onnx", "tokenizer.json"):
            with (self.model_dir / name).open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    model.update(block)
        return tuple(str(UUID(bytes=sha256(model.digest() + chunk.chunk_id.encode() + b"\0" +
                                          chunk.text.encode()).digest()[:16])) for chunk in self.chunks)

    def prepare(self) -> None:
        if self.status == "ready" or monotonic() < self.retry_after:
            return
        try:
            self.sync()
        except QdrantError as exc:
            self.degrade(exc)
        else:
            self.status = "ready"

    def degrade(self, error: QdrantError) -> None:
        self.status = "authorization_error" if error.status in (401, 403) else "unavailable"
        self.retry_after = monotonic() + 15

    def sync(self) -> None:
        try:
            self.request("GET")
        except QdrantError as exc:
            if exc.status != 404:
                raise
            self.request("PUT", data={"vectors": {"size": 384, "distance": "Cosine"}})

        if not self.positions and self.chunks:
            self.ids = self.point_ids()
            self.positions = {point_id: index for index, point_id in enumerate(self.ids)}
        active = self.positions.keys()
        existing = set()
        offset = None
        while True:
            params = {"limit": 256, "with_payload": False, "with_vector": False, "filter": {"must": [INDEX_FILTER]}}
            if offset is not None:
                params["offset"] = offset
            page = self.request("POST", "/points/scroll", params)
            existing.update(str(point["id"]) for point in page["points"])
            offset = page["next_page_offset"]
            if offset is None:
                break
        missing = [i for i, point_id in enumerate(self.ids) if point_id not in existing]
        for start in range(0, len(missing), 32):
            indices = missing[start:start + 32]
            vectors = self.encode([f"passage: {self.chunks[i].text}" for i in indices])
            points = [{"id": self.ids[i], "vector": vector, "payload": {"index": INDEX_VERSION}}
                      for i, vector in zip(indices, vectors)]
            self.request("PUT", "/points?wait=true", {"points": points})
        stale = sorted(existing - active)
        for start in range(0, len(stale), 256):
            self.request("POST", "/points/delete?wait=true", {"points": stale[start:start + 256]})

    def ranked(self, query: str, allowed: set[int] | None, limit: int) -> list[int]:
        self.prepare()
        if self.status != "ready" or not self.ids or allowed == set():
            return []
        filters = [INDEX_FILTER]
        if allowed is not None:
            filters.append({"has_id": [self.ids[index] for index in sorted(allowed)]})
        vector, = self.encode([f"query: {query}"])
        try:
            response = self.request("POST", "/points/query", {"query": vector, "limit": limit,
                                    "score_threshold": 0.81, "filter": {"must": filters}, "with_payload": False,
                                    "with_vector": False})
        except QdrantError as exc:
            self.degrade(exc)
            return []
        return [self.positions[point_id] for item in response["points"] if (point_id := str(item["id"])) in self.positions
                and (allowed is None or self.positions[point_id] in allowed)]
