"""Shared task storage and MCP execution for an agent and its offline baseline."""
import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from .agent_loop import investigate
from .gateway import FIELDS, QUERIES, Session
from .rules import decision, verify
from .store import rows, PDF

def dump(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)

def report(db, task):
    items=rows(db,"SELECT result FROM tasks WHERE task=?",task)
    if not items or not items[0]["result"]:
        raise KeyError(task)
    result=json.loads(items[0]["result"])
    result["trace"]=[json.loads(x["payload"]) for x in rows(db,"SELECT payload FROM traces WHERE task=? ORDER BY seq",task)]
    result["review"]=next(iter(rows(db,"SELECT note,recorded FROM reviews WHERE task=?",task)),None)
    return result

def annotate(db,task,note):
    if not isinstance(note,str) or not 1<=len(note.strip())<=500:
        raise ValueError("请填写 1 至 500 字的复核意见")
    with db:
        if not db.execute("SELECT 1 FROM reviews WHERE task=?",(task,)).fetchone():
            raise ValueError("当前任务无需复核")
        db.execute("UPDATE reviews SET note=?,recorded=? WHERE task=?",
                   (note.strip(),datetime.now(timezone.utc).isoformat(),task))
    return report(db,task)

class Interrupted(Exception):
    """Controlled crash point used only by tests."""

class Unavailable(Exception):
    pass

def signature(db,wo,model,fault,recover):
    parts=[rows(db,q,wo) for q in QUERIES.values()]
    docs=rows(db,"SELECT * FROM docs WHERE project=(SELECT project FROM orders WHERE id=?) ORDER BY file",wo)
    for doc in docs:
        name=doc["file"]
        if (PDF/name).name==name and (PDF/name).is_file():
            doc["current"]=hashlib.sha256((PDF/name).read_bytes()).hexdigest()
    parts.append(docs)
    return hashlib.sha256(dump([parts,model,fault,recover]).encode()).hexdigest()

def run(db,lib,wo,task=None,*,fault="",recover=True,model=None,interrupt_after=None,goal="",diagnose=False):
    if not isinstance(goal,str) or len(goal)>200 or type(diagnose)!=bool:
        raise ValueError("关注点最多 200 字")
    if not model and (goal or diagnose):
        raise ValueError("自主排障需要启用模型")
    task=task or uuid.uuid4().hex
    old=rows(db,"SELECT * FROM tasks WHERE task=?",task)
    if old and old[0]["wo"]!=wo:
        raise ValueError("请求键已用于另一张工单")
    if old and old[0]["result"]:
        previous=report(db,task)
        if (previous.get("goal",""),previous.get("diagnose",False),previous.get("model"),previous.get("simulation",""))!=(goal,diagnose,model,fault):
            raise ValueError("任务参数已变更，请新建任务")
        return previous
    if not rows(db,QUERIES["get_work_order"],wo):
        raise KeyError(wo)
    identity=["agent-v1",model,goal,diagnose] if model else None
    sig=signature(db,wo,identity,fault,recover)
    state=json.loads(old[0]["checkpoint"]) if old and old[0]["signature"]==sig else {}
    with db:
        db.execute("""INSERT INTO tasks VALUES(?,?,?,'running',?,NULL)
                    ON CONFLICT(task) DO UPDATE SET signature=excluded.signature, checkpoint=excluded.checkpoint""",
                   (task,wo,sig,dump(state)))
    seq=db.execute("SELECT count(*) FROM traces WHERE task=?",(task,)).fetchone()[0]
    def event(tool,status,ms=0,**detail):
        nonlocal seq
        seq+=1
        item=dict(step=seq,tool=tool,status=status,ms=round(ms,3),**detail)
        with db:
            db.execute("INSERT INTO traces VALUES(?,?,?)",(task,seq,dump(item)))
            db.execute("UPDATE tasks SET checkpoint=? WHERE task=?",(dump(state),task))
        if interrupt_after==seq:
            raise Interrupted(task)

    if old:
        event("checkpoint","resume" if state else "source_changed",saved=list(state))
    session=Session(db,lib,wo)
    def fetch(tool,**args):
        key=tool+":"+args.get("query",args.get("field",""))+(":retry" if args.get("retry") else "")
        if key in state:
            return state[key]
        for attempt in range(1,4):
            start=time.perf_counter()
            try:
                if tool=="get_inspection" and (fault=="outage" or (fault=="timeout" and attempt==1)):
                    raise TimeoutError("simulated")
                if tool=="search_knowledge" and fault=="retrieval" and not args["local"]:
                    raise ConnectionError("simulated")
                value=session.read(tool,**args)
            except (OSError,RuntimeError,sqlite3.Error) as exc:
                event(tool,type(exc).__name__,(time.perf_counter()-start)*1000,attempt=attempt,args=args)
                if recover and tool=="search_knowledge" and not args["local"]:
                    args["local"]=True
                    event(tool,"fallback_bm25",field=args["field"])
                    continue
                if recover and attempt<3 and isinstance(exc,(OSError,sqlite3.OperationalError)):
                    time.sleep(.02*2**(attempt-1))
                    continue
                raise Unavailable(tool) from exc
            state[key]=value
            info=dict(attempt=attempt,args=args,count=len(value) if isinstance(value,list) else int(bool(value)))
            if tool=="search_knowledge" and value:
                info.update(chunk=value["chunk"],page=value["page"],file=value["file"])
            if tool=="search_public":
                info.update(count=len(value["items"]),route=value["route"],sources=[x["id"] for x in value["items"]])
            event(tool,"ok" if info["count"] else "empty",(time.perf_counter()-start)*1000,**info)
            return value
        raise Unavailable(tool)

    data,ev,public={},{},[]
    try:
        session.connect()
        if model:
            result=investigate(model,goal,diagnose,state,fetch,event,data,ev,public)
        else:
            for name in QUERIES:
                if name!="find_inspection":
                    data[name]=fetch(name)
            if recover and not data["get_inspection"]:
                data["get_inspection"]=fetch("find_inspection")
            if "plan" not in state:
                state["plan"]=list(FIELDS)
                event("plan","fixed",order=state["plan"])
            for k in state["plan"]:
                ev[k]=fetch("search_knowledge",field=k,local=False,retry=False)
                if not ev[k] and recover:
                    ev[k]=fetch("search_knowledge",field=k,local=True,retry=True)
            result=verify(data,ev)
    except Unavailable as exc:
        result=decision("review","UNAVAILABLE",f"{exc} 不可用","核查工具日志和数据源，服务恢复后新建核验。")
    finally:
        session.disconnect()
    if signature(db,wo,identity,fault,recover)!=sig:
        result=decision("review","CHANGED","核验期间数据更新","重新发起核验。")
    result.update(task=task,wo=wo,data=data,evidence=ev,simulation=fault,model=model)
    result.update(mode="agent" if model else "workflow",goal=goal,diagnose=diagnose,public=public,
                  rounds=state.get("agent",{}).get("rounds",0))
    event("verify",result["code"])
    with db:
        db.execute("UPDATE tasks SET state=?,result=? WHERE task=?",(result["status"],dump(result),task))
        if result["status"]!="pass":
            db.execute("INSERT OR IGNORE INTO reviews(task) VALUES(?)",(task,))
    return report(db,task)
