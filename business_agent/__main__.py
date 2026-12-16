import argparse
from contextlib import closing
from .store import connect,seed
from .gateway import Library
from .engine import run,dump
from .web import make_handler,LocalServer

def main():
    p=argparse.ArgumentParser(description="NACC 工单核验 · 合成演示")
    cmd=p.add_subparsers(dest="mode",required=True)
    check=cmd.add_parser("check")
    check.add_argument("wo")
    check.add_argument("--task")
    check.add_argument("--goal",default="",help="核验关注点")
    check.add_argument("--diagnose",action="store_true",help="要求模型查询公开排障资料")
    check.add_argument("--fault",choices=["timeout","outage","retrieval"],default="")
    serve=cmd.add_parser("serve")
    serve.add_argument("--port",type=int,default=8766)
    for sub in (check,serve):
        sub.add_argument("--model",help="开启逐轮工具决策的本机 Ollama 模型，如 qwen3:1.7b")
        sub.add_argument("--qdrant",action="store_true",help="接入本机工单专用集合")
    args=p.parse_args()
    with closing(connect()) as db:
        seed(db)
        primary=None
        if args.qdrant:
            from paper_qdrant import QdrantConfig
            from paper_agent import load_pdf_corpus
            from .store import PDF
            conf=QdrantConfig.from_env()
            if not conf or conf.collection!="nacc_business_v1" or conf.url!="http://127.0.0.1:6333":
                p.error("需要本机 nacc_business_v1 专用集合")
            primary=load_pdf_corpus(PDF,use_models=False,use_reranker=False,qdrant=conf)
            primary.prepare_vectors()
            print(primary.retrieval_mode,flush=True)
        lib=Library(primary=primary)
        if args.mode=="check":
            print(dump(run(db,lib,args.wo,args.task,fault=args.fault,model=args.model,goal=args.goal,diagnose=args.diagnose)))
        else:
            with LocalServer(("127.0.0.1",args.port),make_handler(db,lib,args.model)) as server:
                print(f"http://127.0.0.1:{server.server_port}/",flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
if __name__=="__main__":
    main()
