"""HTTP request/response integration, without requiring a TCP connection."""
from io import BytesIO
import json
import unittest
from types import SimpleNamespace
from http.client import HTTPResponse, HTTPConnection
import os
from .web import make_handler
from .store import connect,seed
from .gateway import Library

class Stream:
    def __init__(self,data):
        self.input=BytesIO(data)
        self.output=BytesIO()
    def makefile(self,*_):
        return self.input
    def sendall(self,data):
        self.output.write(data)

class WebTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=Library()
    def setUp(self):
        db=connect(":memory:")
        self.addCleanup(db.close)
        seed(db)
        self.handler=make_handler(db,self.lib)
        self.handler.log_message=lambda *_:None

    def http(self,path,body=None,code=200,host="127.0.0.1:8766"):
        method="POST" if body is not None else "GET"
        data=json.dumps(body).encode() if body is not None else b""
        raw=f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        s=Stream(raw.encode()+data)
        self.handler(s,("127.0.0.1",1234),SimpleNamespace(server_port=8766))
        response=HTTPResponse(Stream(s.output.getvalue()))
        response.begin()
        self.assertEqual(response.status,code)
        b=response.read()
        return json.loads(b) if response.getheader("Content-Type")=="application/json" else b

    def test_workbench(self):
        self.assertIn("开始核验",self.http("/").decode())
        self.assertEqual(len(self.http("/orders")["orders"]),14)
        task="1"*32
        u="/report/"+task
        body=dict(task=task,wo="WO-2026-001")
        r=self.http("/check",body)
        self.assertEqual(r["code"],"NO_TEST")
        self.assertEqual(self.http("/check",body),r)
        self.assertTrue(self.http(u+"/action").startswith(b"%PDF"))
        self.assertEqual(len(self.http("/orders")["queue"]),1)
        self.http("/review",dict(task=task,note="补交复测记录"))
        self.assertEqual(self.http(u)["review"]["note"],"补交复测记录")
        self.assertFalse(self.http("/orders")["queue"])
        self.assertEqual(self.http("/check",dict(task="a"*32,wo="WO-2026-002"))["status"],"pass")
    def test_boundaries(self):
        self.http("/orders",host="outside",code=403)
        self.http("/check",{"task":"1"*32,"wo":"unknown"},404)
        self.http("/check",{"task":"../"},400)
        self.http("/report/"+"1"*32+"/../",code=404)

    def test_http_client_over_pipes(self):
        # Exchange actual HTTP/1.1 over two OS pipes. No loopback TCP needed.
        from threading import Thread
        from contextlib import ExitStack
        with ExitStack() as stack:
            def pipe():
                r,w=os.pipe()
                return stack.enter_context(os.fdopen(r,"rb",buffering=0)),stack.enter_context(os.fdopen(w,"wb",buffering=0))
            server_in,client_out=pipe()
            client_in,server_out=pipe()
            server=SimpleNamespace(makefile=lambda *_:server_in,sendall=server_out.write)
            client=HTTPConnection("127.0.0.1",8766)
            client.sock=SimpleNamespace(makefile=lambda *_:client_in,sendall=client_out.write,close=lambda:None)
            def serve():
                import contextlib
                with contextlib.closing(connect(":memory:")) as db:
                    seed(db)
                    handler=make_handler(db,self.lib)
                    handler.log_message=lambda *_:None
                    with server_out:
                        handler(server,("127.0.0.1",1234),SimpleNamespace(server_port=8766))
            thread=Thread(target=serve,daemon=True)
            thread.start()
            client.request("POST","/check",json.dumps(dict(wo="WO-2026-002",task="2"*32)),
                           {"Content-Type":"application/json"})
            response=client.getresponse()
            self.assertEqual(response.status,200)
            self.assertEqual(json.loads(response.read())["code"],"OK")
            thread.join(3)
            self.assertFalse(thread.is_alive())
