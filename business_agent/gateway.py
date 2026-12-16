"""Use the project's embedded MCP transport. Each session is bound to one order."""
import json
import re
import hashlib
from mcp.client import MCPClient
from mcp.types import MCPServerConfig
from paper_agent import load_pdf_corpus
from paper_mcp import EmbeddedPaperTransport, PaperMCPServer, error_response
from .store import PDF, rows

FIELDS = {
    "baseline": ("试验记录","正式验证召回率与误报警次数",r"正式验证的故障识别召回率为\s*([\d.]+%)"),
    "gap": ("方案评审","评审待验证项和误报边界",r"待验证项为([^。]+)"),
    "cause": ("故障复盘","异常定位误报警原因",r"误报警与([^。]+?)有关"),
    "action": ("故障复盘","整改措施与复测结果",r"复盘决定([^，]+)"),
}
QUERIES = {
    "get_work_order": "SELECT * FROM orders WHERE id=?",
    "get_equipment": "SELECT e.* FROM equipment e JOIN orders o ON o.device=e.device WHERE o.id=?",
    "get_repair": "SELECT * FROM repairs WHERE wo=?",
    "get_inspection": "SELECT * FROM inspections WHERE wo=? AND linked=1",
    "find_inspection": "SELECT * FROM inspections WHERE wo=?",
    "get_rules": "SELECT r.* FROM rules r JOIN orders o ON r.project=o.project AND r.version=o.version WHERE o.id=?",
}

def index():
    return load_pdf_corpus(PDF, use_models=False, use_reranker=False)

class Library:
    def __init__(self, primary=None):
        self.local = index()
        self.primary = primary or self.local
        self.hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PDF.glob("*.pdf")}

    def search(self, db, wo, field, local=False, retry=False):
        category, query, pattern = FIELDS[field]
        docs = rows(db, """SELECT d.*,e.title FROM docs d JOIN orders o ON d.project=o.project
                    JOIN equipment e ON e.project=o.project WHERE o.id=? AND d.category=?""", wo, category)
        corpus = self.local if local else self.primary
        if len(docs)!=1:
            return None
        doc = docs[0]
        name = doc["file"]
        if (name != f"{doc['project']}-{doc['title']}-{category}.pdf" or
                self.hashes.get(name) != doc["digest"] or not (PDF/name).is_file()
                or hashlib.sha256((PDF/name).read_bytes()).hexdigest()!=doc["digest"]):
            return None
        scope = tuple(k for k,v in corpus.papers.items() if v.source_file == name)
        if not scope:
            return None  # empty paper_ids means GLOBAL in PdfCorpus
        q = doc["title"]+" "+(category+" "+query if retry else query)
        for hit in corpus.rank_chunks(q, scope)[:5]:
            a = hit.evidence
            match = re.search(pattern, a.text)
            if a.source_file==name and f"研发项目 {doc['title']}｜" in a.text and match:
                return dict(file=name, page=a.page, quote=a.text, value=match[1], query=q,
                            digest=doc["digest"], chunk=a.chunk_id)
        return None

class Server(PaperMCPServer):
    name = "work-order"
    def __init__(self, db, library, wo):
        super().__init__(library.local)
        self.db, self.library, self.wo = db, library, wo
        self.tools = {}
        for name in [*QUERIES, "search_knowledge", "search_public"]:
            props = {"wo":{"type":"string","const":wo}}
            if name=="search_public":
                props.update(query={"type":"string","minLength":1,"maxLength":80})
            if name=="search_knowledge":
                props.update(field={"type":"string","enum":list(FIELDS)}, local={"type":"boolean"},
                             retry={"type":"boolean"})
            self.tools[name] = dict(name=name, description=f"Read {name} for the current synthetic order",
                                    annotations={"readOnlyHint":True},
                                    inputSchema=dict(type="object",properties=props,required=list(props),
                                                     additionalProperties=False))

    def handle(self, request):
        if not isinstance(request,dict) or request.get("method")!="tools/call" or not self.ready:
            return super().handle(request)
        rid, p = request.get("id"), request.get("params")
        if request.get("jsonrpc")!="2.0" or type(rid) not in (int,str) or not isinstance(p,dict):
            return error_response(None,-32600,"Invalid RPC request")
        name, a = p.get("name"), p.get("arguments")
        if (not isinstance(name,str) or name not in self.tools or not isinstance(a,dict)
                or a.get("wo")!=self.wo or set(a)!=set(self.tools[name]["inputSchema"]["required"])):
            return error_response(rid,-32602,"Invalid order or tool")
        if name in QUERIES:
            value = rows(self.db, QUERIES[name], self.wo)
        elif name=="search_public":
            query=a["query"]
            if not isinstance(query,str) or not query.strip() or len(query)>80:
                return error_response(rid,-32602,"Invalid query")
            from .public_search import PublicSearch
            search=getattr(self.library,"public_search",None)
            if search is None or search.db is not self.db:
                search=self.library.public_search=PublicSearch(self.db)
            result=search.search(query)
            value={"route":result["route"],"items":result["items"][:3]}
        else:
            if (not isinstance(a["field"],str) or a["field"] not in FIELDS
                    or any(type(a[k])!=bool for k in ("local","retry"))):
                return error_response(rid,-32602,"Invalid evidence query")
            value = self.library.search(self.db, **a)
        return dict(jsonrpc="2.0",id=rid,result={"isError":False,"content":[
            {"type":"text","text":json.dumps(value,ensure_ascii=False)}]})

class Session(MCPClient):
    def __init__(self, db, library, wo):
        super().__init__(MCPServerConfig(name=Server.name))
        self.server = Server(db,library,wo)

    def _make_transport(self):
        return EmbeddedPaperTransport(self.server)

    def read(self, name, **kwargs):
        r = self.call_tool_result(name, dict(wo=self.server.wo, **kwargs))
        if r.get("isError"):
            raise RuntimeError(name)
        return json.loads(r["content"][0]["text"])
