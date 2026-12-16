"""Single-user local demonstration. Only loopback requests are served."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import hashlib
import json
import re
from .store import PDF, rows
from .public_search import PublicSearch
from .engine import run, report, annotate, dump

def make_handler(db, lib, model=None):
    references=lib.public_search=PublicSearch(db)
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,payload,mime="application/json"):
            data=payload if isinstance(payload,bytes) else dump(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type",mime)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            host=f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host")!=host or self.headers.get("Origin","http://"+host)!="http://"+host:
                return self.send(403,{"error":"仅限本机同源访问"})
            try:
                if self.command=="POST":
                    return self.post()
                if self.path=="/":
                    return self.send(200,Path(__file__).with_name("index.html").read_bytes(),"text/html; charset=utf-8")
                if self.path=="/orders":
                    orders=rows(db,"""SELECT o.*,e.kind,e.title,e.target,e.fault,
                        (SELECT task FROM tasks WHERE wo=o.id AND result IS NOT NULL ORDER BY rowid DESC LIMIT 1) AS latest
                        FROM orders o JOIN equipment e ON e.device=o.device ORDER BY o.id""")
                    queue=rows(db,"""SELECT t.task,t.wo,t.state,r.note FROM reviews r JOIN tasks t USING(task)
                                  WHERE r.note IS NULL ORDER BY t.rowid DESC""")
                    return self.send(200,dict(orders=orders,queue=queue,model=model))
                m=re.fullmatch(r"/report/([a-f0-9]{32})(?:/(baseline|gap|cause|action))?",self.path)
                if m:
                    result=report(db,m[1])
                    if not m[2]:
                        return self.send(200,result)
                    ev=result["evidence"].get(m[2])
                    if ev and Path(ev["file"]).name==ev["file"]:
                        raw=(PDF/ev["file"]).read_bytes()
                        if hashlib.sha256(raw).hexdigest()!=ev["digest"]:
                            return self.send(409,{"error":"文档版本已变更"})
                        return self.send(200,raw,"application/pdf")
                raise KeyError
            except (KeyError,FileNotFoundError):
                self.send(404,{"error":"工单或资料不存在"})
            except (ValueError,TypeError) as exc:
                self.send(400,{"error":str(exc)})
            except Exception:
                self.send(500,{"error":"核验未完成，请检查本地服务后重试"})
                raise

        def post(self):
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=8192 or self.headers.get_content_type()!="application/json":
                raise ValueError("请求类型或长度无效")
            body=json.loads(self.rfile.read(size))
            if self.path=="/references" and isinstance(body,dict):
                return self.send(200,references.search(body.get("query",""),body.get("category",""),body.get("kind","")))
            if not isinstance(body,dict) or not re.fullmatch("[a-f0-9]{32}",str(body.get("task",""))):
                raise ValueError("请求键无效")
            if self.path=="/check" and isinstance(body.get("wo"),str):
                return self.send(200,run(db,lib,body["wo"],body["task"],model=model,goal=body.get("goal",""),diagnose=body.get("diagnose",False)))
            if self.path=="/review":
                return self.send(200,annotate(db,body["task"],body.get("note")))
            raise KeyError
        do_POST=do_GET
    return Handler

class LocalServer(HTTPServer):
    def get_request(self):
        sock,addr=super().get_request()
        sock.settimeout(20)
        return sock,addr
