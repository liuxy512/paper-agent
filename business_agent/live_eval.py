"""Live agent smoke test on a private copy of the demo DB. No write to real orders."""
import argparse
import json
import sqlite3
from contextlib import closing
from time import perf_counter

from paper_agent import load_pdf_corpus
from paper_qdrant import QdrantConfig
from .engine import run
from .gateway import Library
from .store import PDF, OUT, connect

EXPECTED="NO_TEST OK LIMIT DEVICE CONFLICT STALE OK LIMIT SCOPE RULE FIELD ACTION SCOPE DEVICE".split()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="qwen3:1.7b")
    parser.add_argument("--qdrant",action="store_true")
    args=parser.parse_args()
    primary=None
    if args.qdrant:
        conf=QdrantConfig.from_env()
        if not conf or conf.collection!="nacc_business_v1" or conf.url!="http://127.0.0.1:6333":
            parser.error("需要工单专用本地向量库")
        primary=load_pdf_corpus(PDF,use_models=False,use_reranker=False,qdrant=conf)
        primary.prepare_vectors()
        if primary.vector_status!="ready":
            raise SystemExit("Qdrant not ready")
    lib=Library(primary=primary)
    directory=OUT/"live-agent"
    directory.mkdir(parents=True,exist_ok=True)
    summary=[]
    with closing(connect(":memory:")) as db:
        with closing(sqlite3.connect((OUT/"demo.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as src:
            src.backup(db)
        for number,code in enumerate(EXPECTED+["NO_TEST"],1):
            order=f"WO-2026-{number if number<=14 else 2:03}"
            if number==15:
                # Controlled intervention only in the in-memory copy.
                db.execute("DELETE FROM inspections WHERE wo=?",(order,))
            start=perf_counter()
            result=run(db,lib,order,model=args.model,diagnose=number==3,
                       goal="查询轴承振动异常的公开资料" if number==3 else "")
            steps=[s for s in result["trace"] if s["tool"]=="agent"]
            actions=[s.get("action",s["status"]) for s in steps]
            ok=(result["code"]==code and actions[-1:]==["finish"] and
                all(s["status"] in ("ollama","finish_blocked") for s in steps)
                and (number!=3 or any(x["items"] for x in result["public"]))
                and (not primary or primary.vector_status=="ready"))
            item=dict(probe=number,wo=order,expected=code,actual=result["code"],ok=ok,
                      seconds=round(perf_counter()-start,3),actions=actions)
            summary.append(item)
            (directory/f"{number:02}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
            print(number,code,result["code"],ok,item["seconds"],actions,flush=True)
    (directory/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    if not all(i["ok"] for i in summary):
        raise SystemExit(1)

if __name__=="__main__":
    main()
