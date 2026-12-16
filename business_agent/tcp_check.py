"""Optional end-to-end localhost gate for machines allowing TCP."""
from contextlib import closing
from threading import Thread
from http.client import HTTPConnection
import json
import unittest
from .store import connect,seed
from .gateway import Library
from .web import make_handler,LocalServer

class TCPTest(unittest.TestCase):
    def test_live(self):
        with closing(connect(":memory:")) as db:
            seed(db)
            with LocalServer(("127.0.0.1",0),make_handler(db,Library())) as server:
                server.timeout=3
                received=[]
                def client():
                    try:
                        with closing(HTTPConnection("127.0.0.1",server.server_port,timeout=4)) as c:
                            c.request("POST","/check",json.dumps({"wo":"WO-2026-001","task":"a"*32}),
                                      {"Content-Type":"application/json"})
                            received.append(json.loads(c.getresponse().read())["code"])
                    except OSError as e:
                        received.append(str(e))
                worker=Thread(target=client,daemon=True)
                worker.start()
                server.handle_request()
                worker.join(5)
                self.assertEqual(received,["NO_TEST"])
