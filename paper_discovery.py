"""Opt-in scholarly metadata search and licensed PDF retrieval."""
from __future__ import annotations

import json
import re
import ssl
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from xml.etree import ElementTree

ARXIV = "https://export.arxiv.org/api/query"
OPENALEX = "https://api.openalex.org/works"
SOURCES = ("arxiv", "openalex")
METADATA_LIMIT = 2 * 1024 * 1024
PDF_HOSTS = frozenset({
    "arxiv.org", "export.arxiv.org", "openaccess.thecvf.com", "aclanthology.org",
    "pmc.ncbi.nlm.nih.gov", "europepmc.org", "www.ebi.ac.uk", "journals.plos.org",
    "www.mdpi.com", "mdpi-res.com", "www.frontiersin.org",
    "link.springer.com", "bmcresnotes.biomedcentral.com", "www.nature.com", "www.matec-conferences.org",
    "www.jmlr.org", "jmlr.org", "openreview.net", "proceedings.mlr.press",
})
LICENSES = frozenset({"cc0", "cc-by", "cc-by-sa", "cc-by-nd", "cc-by-nc", "cc-by-nc-sa", "cc-by-nc-nd"})
ARXIV_ID = re.compile(r"(?P<base>\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*(?:\.[A-Z]{2})?/\d{7})(?P<version>v[1-9]\d*)?")
OPENALEX_ID = re.compile(r"W[1-9]\d{0,15}")
DOI = re.compile(r"10\.\d{4,9}/[^\s<>]+", re.I)
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
CHINESE_TERMS = {
    "滚动轴承": "rolling bearing", "轴承": "bearing", "故障诊断": "fault diagnosis",
    "跨工况": "cross operating conditions", "跨载荷": "cross load",
    "跨转速": "cross speed", "领域自适应": "domain adaptation", "迁移学习": "transfer learning",
    "剩余寿命": "remaining useful life", "振动": "vibration", "时序预测": "time series forecasting",
}


class DiscoveryError(ValueError):
    def __init__(self, message: str, status: int = 400, retry_after: int | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def allowed_url(url: object, hosts: frozenset[str]) -> bool:
    if not isinstance(url, str) or not url or len(url) > 2000 or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        return False
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and parsed.hostname in hosts and parsed.port in (None, 443)
                and parsed.username is None and parsed.password is None and not parsed.fragment)
    except ValueError:
        return False


class RestrictedRedirect(HTTPRedirectHandler):
    max_redirections = 4

    def __init__(self, hosts: frozenset[str]):
        self.hosts = hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed_url(newurl, self.hosts):
            raise DiscoveryError("来源重定向到不受支持的地址。", 502)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def retry_delay(header: str) -> int:
    try:
        return max(1, int(header))
    except ValueError:
        try:
            when = parsedate_to_datetime(header)
            return max(1, int((when - datetime.now(timezone.utc)).total_seconds()) + 1)
        except (TypeError, ValueError, OverflowError):
            return 60


class RateGate:
    def __init__(self, interval: float):
        self.interval = interval
        self.lock = Lock()
        self.next_start = 0.0
        self.blocked_until = 0.0

    def run(self, request):
        if not self.lock.acquire(timeout=20):
            raise DiscoveryError("该论文来源正在处理另一请求。", 429, 3)
        try:
            if (delay := self.blocked_until - monotonic()) > 0:
                raise DiscoveryError("该论文来源限流，请稍后重试。", 429, int(delay) + 1)
            sleep(max(0, self.next_start - monotonic()))
            self.next_start = monotonic() + self.interval
            try:
                return request()
            except DiscoveryError as exc:
                if exc.retry_after:
                    self.blocked_until = monotonic() + exc.retry_after
                raise
        finally:
            self.lock.release()


# A shared process gate covers both embedded MCP and direct API requests.
_GATES = {"arxiv": RateGate(3.1), "openalex": RateGate(1.0), "pdf": RateGate(1.0)}


class PublicHTTP:
    def __init__(self):
        try:
            import truststore
        except ImportError:
            self.context = ssl.create_default_context()
        else:
            self.context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def fetch(self, url: str, *, source: str, hosts: frozenset[str], limit: int = METADATA_LIMIT) -> tuple[bytes, str]:
        if not allowed_url(url, hosts):
            raise DiscoveryError("该下载地址不在支持的 HTTPS 来源内。", 422)

        def request():
            opener = build_opener(HTTPSHandler(context=self.context), RestrictedRedirect(hosts))
            req = Request(url, headers={"User-Agent": "NACC-Research/1.0 (local academic search)"})
            try:
                with opener.open(req, timeout=15) as response:
                    length = response.headers.get("Content-Length", "")
                    if length.isdecimal() and int(length) > limit:
                        raise DiscoveryError("来源文件超过允许大小。", 422)
                    data = bytearray()
                    deadline = monotonic() + 45
                    while True:
                        if monotonic() >= deadline:
                            raise DiscoveryError("读取论文来源超时。", 504)
                        block = response.read1(min(65536, limit + 1 - len(data)))
                        if not block:
                            return bytes(data), response.geturl()
                        data.extend(block)
                        if len(data) > limit:
                            raise DiscoveryError("来源文件超过允许大小。", 422)
            except HTTPError as exc:
                with exc:
                    if exc.code in (429, 503) and (exc.code == 429 or exc.headers.get("Retry-After")):
                        raise DiscoveryError("该论文来源限流，请稍后重试。", 429,
                                             retry_delay(exc.headers.get("Retry-After", ""))) from None
                    status = 404 if exc.code == 404 else 502
                    raise DiscoveryError(f"论文来源返回 HTTP {exc.code}。", status) from None
            except (URLError, TimeoutError, OSError, HTTPException):
                raise DiscoveryError("无法连接论文来源，请检查网络和 HTTPS 信任配置。", 502) from None

        return _GATES[source].run(request)


def short_text(value: object, limit: int = 400) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def doi_id(value: object) -> str | None:
    doi = short_text(value).lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    return doi if DOI.fullmatch(doi) else None


def arxiv_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if "://" in value:
        parsed = urlsplit(value)
        if parsed.hostname not in {"arxiv.org", "export.arxiv.org", "www.arxiv.org"}:
            return None
        value = re.sub(r"^/(?:abs|pdf)/", "", parsed.path, count=1).removesuffix(".pdf")
    parsed = ARXIV_ID.fullmatch(value)
    return parsed[0] if parsed else None


def license_code(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if value in LICENSES:
        return value
    match = re.fullmatch(r"https?://creativecommons\.org/licenses/([a-z-]+)/\d\.\d(?:/.*)?", value)
    if match and "cc-" + match[1] in LICENSES:
        return "cc-" + match[1]
    if re.fullmatch(r"https?://creativecommons\.org/publicdomain/zero/1\.0/?", value):
        return "cc0"
    return None


@dataclass(frozen=True)
class Publication:
    key: str
    title: str
    year: int | None
    doi: str | None
    arxiv: str | None
    landing_url: str
    pdf_url: str | None = None
    license: str | None = None
    license_url: str | None = None
    alternatives: tuple[tuple[str, str], ...] = ()

    @property
    def source(self) -> str:
        return self.key.partition(":")[0]

    @property
    def identities(self) -> set[str]:
        keys = {self.key}
        if self.doi:
            keys.add("doi:" + self.doi)
        if self.arxiv and (match := ARXIV_ID.fullmatch(self.arxiv)):
            keys.add("arxiv:" + match["base"].lower())
        return keys

    def public(self) -> dict:
        return {"key": self.key, "source": self.source, "title": self.title, "year": self.year, "doi": self.doi,
                "arxiv": self.arxiv, "landing_url": self.landing_url, "license": self.license,
                "availability": ("licensed" if self.pdf_url and self.license else
                                 "check_license" if self.source == "arxiv" else "metadata_only")}


class LicenseLink(HTMLParser):
    def __init__(self):
        super().__init__()
        self.url = None
        self.in_license = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and "abs-license" in (attrs.get("class") or "").split():
            self.in_license = True
        if tag == "a" and self.in_license and license_code(attrs.get("href")):
            self.url = attrs["href"]

    def handle_endtag(self, tag):
        if tag == "div":
            self.in_license = False


def parse_arxiv(data: bytes) -> list[Publication]:
    if re.search(br"<!\s*(?:DOCTYPE|ENTITY)", data, re.I):
        raise DiscoveryError("arXiv 元数据格式无效。", 502)
    try:
        root = ElementTree.fromstring(data)
        if root.tag != ATOM + "feed":
            raise ValueError
        papers = []
        for entry in root.findall(ATOM + "entry"):
            ident = arxiv_id(entry.findtext(ATOM + "id"))
            title = short_text(entry.findtext(ATOM + "title"))
            if not ident or not title:
                continue
            ident_url = quote(ident, safe="/")
            date = entry.findtext(ATOM + "published", "")[:4]
            papers.append(Publication("arxiv:" + ident, title, int(date) if date.isdigit() else None,
                                      doi_id(entry.findtext(ARXIV_NS + "doi")), ident,
                                      "https://arxiv.org/abs/" + ident_url))
        return papers
    except (ValueError, ElementTree.ParseError):
        raise DiscoveryError("arXiv 元数据格式无效。", 502) from None


def parse_openalex(work: object, hosts: frozenset[str]) -> Publication | None:
    if not isinstance(work, dict):
        return None
    ident = short_text(work.get("id")).removeprefix("https://openalex.org/")
    title = short_text(work.get("title"))
    if not OPENALEX_ID.fullmatch(ident) or not title:
        return None
    locations = [work.get("best_oa_location"), *(work.get("locations") or [])]
    doi = doi_id(work.get("doi"))
    arxiv = arxiv_id(doi.removeprefix("10.48550/arxiv.")) if doi and doi.startswith("10.48550/arxiv.") else None
    choices = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        pdf_url = location.get("pdf_url")
        arxiv = arxiv or arxiv_id(location.get("landing_page_url")) or arxiv_id(pdf_url)
        license_name = license_code(location.get("license"))
        if location.get("is_oa") is True and license_name and allowed_url(pdf_url, hosts):
            choices.append((pdf_url, license_name))
    choices = list(dict.fromkeys(choices))
    pdf, license_name = choices[0] if choices else (None, None)
    year = work.get("publication_year")
    return Publication("openalex:" + ident, title, year if type(year) is int else None, doi, arxiv,
                       "https://openalex.org/" + ident, pdf, license_name, alternatives=tuple(choices[1:]))


def academic_queries(query: object, english_query: object = "") -> tuple[str, str]:
    if (not isinstance(query, str) or not 1 <= len(query.strip()) <= 250 or
            not isinstance(english_query, str) or len(english_query) > 250):
        raise DiscoveryError("请输入 1 至 250 字符的学术关键词，英文检索词可留空。")
    primary = short_text(query)
    english = short_text(english_query)
    if not english and re.search(r"[\u3400-\u9fff]", primary):
        unconverted = primary
        phrases = []
        for term, phrase in CHINESE_TERMS.items():
            if term in unconverted:
                phrases.append(phrase)
                unconverted = unconverted.replace(term, " ")
        if phrases:
            phrases.extend(re.findall(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", unconverted))
            english = " ".join(phrases)
    return primary, english


def group_publications(papers: list[Publication]) -> list[list[Publication]]:
    groups: list[tuple[set[str], list[Publication]]] = []
    for paper in papers:
        keys = paper.identities
        matches = [i for i, (known, _) in enumerate(groups) if keys & known]
        if not matches:
            groups.append((keys, [paper]))
            continue
        current_keys, current_papers = groups[matches[0]]
        current_keys.update(keys)
        for i in reversed(matches[1:]):
            other_keys, other_papers = groups.pop(i)
            current_keys.update(other_keys)
            current_papers.extend(other_papers)
        if all(item.key != paper.key for item in current_papers):
            current_papers.append(paper)
    return [members for _, members in groups]


class PaperDiscovery:
    def __init__(self, transport: PublicHTTP | None = None, *, openalex_key: str = "", extra_hosts: tuple[str, ...] = ()):
        self.transport = PublicHTTP() if transport is None else transport
        self.openalex_key = openalex_key
        if any(not re.fullmatch(r"(?=.{1,253}$)(?:[a-z0-9][a-z0-9-]*\.)+[a-z][a-z0-9-]*", host)
               or host.endswith((".localhost", ".local", ".internal", ".test", ".onion")) for host in extra_hosts):
            raise ValueError("PAPER_OA_PDF_HOSTS 需要使用公网 HTTPS 来源的精确域名。")
        self.pdf_hosts = PDF_HOSTS.union(extra_hosts)
        self.cache: dict[str, tuple[float, Publication]] = {}
        self.lock = Lock()

    def _remember(self, records: list[Publication], *, alias: str | None = None) -> None:
        expires = monotonic() + 300
        with self.lock:
            for paper in records:
                self.cache[paper.key] = expires, paper
            if alias and records:
                self.cache[alias] = expires, records[0]
            for key in list(self.cache)[:-256]:
                del self.cache[key]

    def _arxiv(self, **params) -> list[Publication]:
        data, _ = self.transport.fetch(ARXIV + "?" + urlencode(params), source="arxiv",
                                       hosts=frozenset({"export.arxiv.org"}))
        return parse_arxiv(data)

    def _openalex(self, ident="", **params):
        params["select"] = "id,doi,title,publication_year,best_oa_location,locations"
        if self.openalex_key:
            params["api_key"] = self.openalex_key
        data, _ = self.transport.fetch(OPENALEX + ident + "?" + urlencode(params), source="openalex",
                                       hosts=frozenset({"api.openalex.org"}))
        try:
            raw = json.loads(data)
            values = [raw] if ident else raw["results"]
            return [paper for value in values if (paper := parse_openalex(value, self.pdf_hosts))]
        except (ValueError, TypeError, KeyError, AttributeError):
            raise DiscoveryError("OpenAlex 元数据格式无效。", 502) from None

    def search(self, query: object, english_query: object = "", source: object = "both", limit: int = 10) -> dict:
        primary, english = academic_queries(query, english_query)
        if source not in (*SOURCES, "both") or type(limit) is not int or not 1 <= limit <= 12:
            raise DiscoveryError("请选择有效的论文来源，每来源最多 12 条。")
        selected = SOURCES if source == "both" else (source,)
        records = []
        statuses = {}
        for name in selected:
            try:
                term = english or primary
                found = self._search_source(name, term, limit)
                if not found and term != primary:
                    term = primary
                    found = self._search_source(name, term, limit)
                statuses[name] = {"count": len(found), "query": term}
                records.extend(found)
            except DiscoveryError as exc:
                statuses[name] = {"error": str(exc), "status": exc.status, "retry_after": exc.retry_after}
        self._remember(records)
        groups = []
        for group in group_publications(records):
            ranked = sorted(group, key=lambda p: ("licensed", "check_license", "metadata_only").index(
                p.public()["availability"]))
            public = ranked[0].public()
            public["editions"] = [item.public() for item in ranked]
            groups.append(public)
        return {"query": primary, "english_query": english, "sources": statuses, "results": groups}

    def _search_source(self, source: str, term: str, limit: int) -> list[Publication]:
        if source == "openalex":
            return self._openalex(**{"search": term, "per-page": limit, "filter": "is_oa:true"})
        # Only pass field terms derived from words, never raw arXiv query syntax.
        tokens = re.findall(r"[\w.-]+", term)[:12]
        if not tokens:
            raise DiscoveryError("检索词没有可查询的文字。")
        fields = [f"all:{token}" if token.isalnum() and token.upper() not in {"AND", "OR", "NOT"}
                  else f'all:"{token}"' for token in tokens]
        return self._arxiv(search_query=" AND ".join(fields), start=0, max_results=limit)

    def lookup(self, key: object) -> Publication:
        if not isinstance(key, str) or len(key) > 120:
            raise DiscoveryError("请输入 arXiv 编号或 OpenAlex W 编号。")
        key = key.strip()
        arxiv = arxiv_id(re.sub(r"^arxiv:", "", key, flags=re.I))
        openalex = key.lower().removeprefix("openalex:").removeprefix("https://openalex.org/").upper()
        if arxiv:
            key = "arxiv:" + arxiv
        elif OPENALEX_ID.fullmatch(openalex):
            key = "openalex:" + openalex
        else:
            raise DiscoveryError("请输入 arXiv 编号或 OpenAlex W 编号。")
        with self.lock:
            cached = self.cache.get(key)
        if cached and cached[0] > monotonic():
            return cached[1]
        if arxiv:
            matches = self._arxiv(id_list=arxiv, max_results=1)
            matches = [p for p in matches if p.arxiv == arxiv or
                       (not ARXIV_ID.fullmatch(arxiv)["version"] and "arxiv:" + arxiv.lower() in p.identities)]
        else:
            matches = [p for p in self._openalex("/" + openalex) if p.key == key]
        if not matches:
            raise DiscoveryError("该论文编号未找到。", 404)
        self._remember(matches, alias=key)
        return matches[0]

    def download(self, paper: Publication, limit: int) -> tuple[Publication, bytes, str]:
        if paper.source == "arxiv":
            data, landing = self.transport.fetch(paper.landing_url, source="arxiv", hosts=frozenset({"arxiv.org"}))
            if arxiv_id(landing) != paper.arxiv:
                raise DiscoveryError("arXiv 返回的论文版本与元数据不一致。", 422)
            parser = LicenseLink()
            parser.feed(data.decode("utf-8", errors="replace"))
            allowed = license_code(parser.url)
            if allowed:
                paper = replace(paper, license=allowed, license_url=parser.url,
                                pdf_url="https://arxiv.org/pdf/" + quote(paper.arxiv, safe="/"))
        if not paper.pdf_url or not paper.license:
            raise DiscoveryError("该记录缺少可自动入库的开放许可，或没有受支持的公开 PDF 地址。", 422)
        last_error = None
        for url, license_name in ((paper.pdf_url, paper.license), *paper.alternatives):
            try:
                data, final_url = self.transport.fetch(url, source="arxiv" if paper.source == "arxiv" else "pdf",
                                                       hosts=self.pdf_hosts, limit=limit)
                if b"%PDF-" not in data[:1024]:
                    raise DiscoveryError("公开链接未直接返回有效 PDF。", 422)
                return replace(paper, pdf_url=url, license=license_name, alternatives=()), data, final_url
            except DiscoveryError as exc:
                if exc.status == 429:
                    raise
                last_error = exc
        raise last_error


class OpenPaperRecords:
    """Bind scholarly identities and licensing to the bytes of an active PDF."""
    def __init__(self, library: Path):
        self.library = library
        self.directory = library / ".open-papers"

    def find(self, publication: Publication, pdf_path) -> dict | None:
        if self.directory.is_symlink() or self.directory.resolve().parent != self.library:
            raise DiscoveryError("论文来源记录目录无效。")
        for path in self.directory.glob("*.json"):
            if path.is_symlink():
                continue
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                if not publication.identities.intersection(item["identities"]):
                    continue
                stored = pdf_path(item["paper_id"])
                if stored is not None and stored.name == item["filename"] and stored.stat().st_size == item["size"]:
                    with stored.open("rb") as file:
                        digest = sha256()
                        for block in iter(lambda: file.read(1024 * 1024), b""):
                            digest.update(block)
                    if digest.hexdigest() == item["sha256"]:
                        return item
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue
        return None

    def write(self, paper_id: str, filename: str, digest: str, size: int,
              publication: Publication, final_url: str) -> dict:
        self.directory.mkdir(exist_ok=True)
        if self.directory.is_symlink() or self.directory.resolve().parent != self.library:
            raise DiscoveryError("论文来源记录目录无效。")
        record = {"paper_id": paper_id, "filename": filename, "sha256": digest, "size": size,
                  "retrieved_at": datetime.now(timezone.utc).isoformat(), "publication": asdict(publication),
                  "identities": sorted(publication.identities), "downloaded_from": final_url}
        name = f"{paper_id}-{sha256(publication.key.encode()).hexdigest()[:16]}.json"
        with NamedTemporaryFile("w", dir=self.directory, encoding="utf-8", delete=False) as file:
            temporary = Path(file.name)
            try:
                json.dump(record, file, ensure_ascii=False, indent=2)
                file.close()
                temporary.replace(self.directory / name)
            finally:
                file.close()
                temporary.unlink(missing_ok=True)
        return record
