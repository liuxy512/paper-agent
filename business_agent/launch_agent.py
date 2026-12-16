"""Windows local demo: reuse running services or start project-local instances."""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from .store import WORK,OUT

MODEL="qwen3:1.7b"

def occupied(port):
    with socket.socket() as test:
        try:
            test.bind(("127.0.0.1",port))
        except OSError:
            return True
    return False

def get(url,headers=None):
    req=urllib.request.Request(url,headers=headers or {})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=3) as r:
        return json.load(r)

def start():
    service=OUT/"qdrant-local"
    children=[]
    def spawn(args,folder,filename,env):
        with (OUT/filename).open("ab") as log:
            children.append(subprocess.Popen(args,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,
                                             creationflags=subprocess.CREATE_NO_WINDOW))
    if occupied(8766):
        print("8766 已被占用，请检查现有工作台。")
        return 1
    ollama="http://127.0.0.1:11434"
    url="http://127.0.0.1:6333"
    try:
        if not occupied(11434):
            cache=next((WORK/"phase3").glob("*/*/fresh-cache/ollama-models"),None)
            env=dict(os.environ,OLLAMA_NO_CLOUD="1",OLLAMA_HOST="127.0.0.1:11434")
            if cache:
                env["OLLAMA_MODELS"]=str(cache)
            spawn([shutil.which("ollama") or "ollama","serve"],OUT,"agent-start-model.log",env)
        # Read the local DPAPI-protected project key. It never appears on a command line.
        command=("$ErrorActionPreference='Stop'; $s=Get-Content -LiteralPath ./access.dpapi | ConvertTo-SecureString; "
                 "[System.Net.NetworkCredential]::new('', $s).Password")
        key=subprocess.check_output([shutil.which("pwsh.exe") or "powershell.exe","-NoProfile","-NonInteractive","-Command",command],
                                    cwd=service,creationflags=subprocess.CREATE_NO_WINDOW).decode("ascii").strip()
        if not key:
            raise RuntimeError("缺少本机向量库密钥")
        if not occupied(6333):
            spawn([str(WORK/"qdrant-1.16.3"/"qdrant.exe"),"--disable-telemetry"],service,"agent-start-vectors.log",
                  dict(os.environ,QDRANT__SERVICE__HOST="127.0.0.1",QDRANT__SERVICE__API_KEY=key))
        for _ in range(35):
            try:
                tags=get(ollama+"/api/tags")
                collections=get(url+"/collections",{"api-key":key})
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("请检查本机 Ollama 和 Qdrant 运行状态")
        if MODEL not in {m["name"] for m in tags["models"]}:
            raise RuntimeError("本机 Ollama 缺少 "+MODEL)
        if "nacc_business_v1" not in {c["name"] for c in collections["result"]["collections"]}:
            raise RuntimeError("未找到工单专用集合，请核对 Qdrant 实例")
        print("正在预热 "+MODEL+"，首次启动可能需要一两分钟。",flush=True)
        request=urllib.request.Request(ollama+"/api/generate",
              json.dumps(dict(model=MODEL,prompt="OK",stream=False,think=False,
                              options=dict(num_ctx=4096,num_predict=2))).encode(),{"Content-Type":"application/json"})
        with urllib.request.urlopen(request,timeout=180) as response:
            if not json.load(response).get("done"):
                raise RuntimeError("预热未完成")
        env=dict(os.environ,PAPER_QDRANT_URL=url,PAPER_QDRANT_COLLECTION="nacc_business_v1",
                 PAPER_QDRANT_API_KEY=key,NACC_OLLAMA_PORT="11434")
        return subprocess.call([sys.executable,"-X","utf8","-m","business_agent","serve","--model",MODEL,"--qdrant"],env=env)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)

if __name__=="__main__":
    sys.exit(start())
