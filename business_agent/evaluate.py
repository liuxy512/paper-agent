"""Four offline policies on matched synthetic inputs. No generated labels in the decision engine."""
from contextlib import closing
import math
import json
from time import perf_counter
from .store import connect, catalog, sample, rows, OUT
from .engine import run
from .gateway import Library, Session

# Case, repetitions, expected disposition, expected primary reason
CASES = [
    ("good",60,"pass","OK"),("missing",28,"missing","NO_TEST"),("blank",12,"missing","FIELD"),
    ("low",20,"reject","LIMIT"),("alarms",20,"reject","LIMIT"),("wrong",30,"review","DEVICE"),
    ("conflict",30,"review","CONFLICT"),("stale",10,"missing","STALE"),("version",10,"review","SCOPE"),
    ("cross",30,"missing","EVIDENCE"),("timeout",10,"pass","OK"),("retrieval",10,"pass","OK"),
    ("outage",10,"review","UNAVAILABLE"),("multi",20,"review","DEVICE")]
def fixture():
    i=0
    for case,n,status,code in CASES:
        for _ in range(n):
            i+=1
            yield dict(id=f"E{i:03}",case=case,project=f"RD{(i*7)%24+1:02}",expected=status,reason=code,
                       fault=case if case in ("timeout","retrieval","outage") else "",
                       split="project_subset" if (i*7)%24>=18 else "main")

def basic(lib,eq):
    # Conservative retrieval-only comparator. No access to structured measurements.
    hits=lib.local.rank_chunks(eq["title"]+" 误报整改后复测结果 召回率 漏检率 能否关单",())[:5]
    sources=[h.evidence.source_file for h in hits]
    return dict(status="missing" if hits else "review",sources=sources,
                mixed=any(not f.startswith(eq["project"]+"-") for f in sources))

def simple(db,lib,wo,fault):
    # Single attempt with one result and numerical limits, no provenance checks.
    s=Session(db,lib,wo)
    s.connect()
    try:
        if fault in ("outage","timeout"):
            raise TimeoutError
        tests=s.read("get_inspection")
        rules=s.read("get_rules")[0]
        if fault=="retrieval":
            raise ConnectionError
        proof=s.read("search_knowledge",field="action",local=False,retry=False)
        if not tests or not proof or tests[0]["recall"] is None:
            return dict(status="missing")
        t=tests[0]
        ok=t["recall"]>=rules["min_recall"] and t["alarms"]<=rules["max_alarms"] and t["miss"]<=rules["max_miss"]
        return dict(status="pass" if ok else "reject")
    except OSError:
        return dict(status="review")
    finally:
        s.disconnect()

def measure(items,k):
    unsafe=[r for r in items if r["expected"]!="pass"]
    recovered=[r for r in items if r["fault"] in ("timeout","retrieval")]
    times=sorted(r[k]["ms"] for r in items)
    return dict(total=len(items),matched=sum(r[k]["status"]==r["expected"] for r in items),
                unsafe=len(unsafe),false_pass=sum(r[k]["status"]=="pass" for r in unsafe),
                recovery_total=len(recovered), recovered=sum(r[k]["status"]=="pass" for r in recovered),
                p95_ms=times[math.ceil(.95*len(times))-1])

def evaluate():
    OUT.mkdir(exist_ok=True,parents=True)
    lib=Library()
    records=[]
    with closing(connect(":memory:")) as db:
        catalog(db)
        for i,row in enumerate(fixture()):
            wo,p,case,fault=row["id"],row["project"],row["case"],row["fault"]
            sample(db,wo,p,case,i)
            eq=rows(db,"SELECT * FROM equipment WHERE project=?",p)[0]
            if case=="cross":
                # Replace the project's mapping with a different project's review.
                db.execute("UPDATE docs SET project='hidden' WHERE project=? AND category='故障复盘'",(p,))
                db.execute("UPDATE docs SET project=? WHERE project=? AND category='故障复盘'",
                           (p,"RD01" if p!="RD01" else "RD02"))
            db.commit()
            for k in "ABCD":
                start=perf_counter()
                if k=="A":
                    result=basic(lib,eq)
                elif k=="B":
                    result=simple(db,lib,wo,fault)
                else:
                    r=run(db,lib,wo,task=k+wo,recover=k=="D",fault=fault)
                    result=dict(status=r["status"],code=r["code"],trace=[x["status"] for x in r["trace"]],
                                evidence=[a["file"] for a in r["evidence"].values() if a])
                    if k=="D":
                        row["input"]=r["data"]
                result["ms"]=round((perf_counter()-start)*1000,3)
                row[k]=result
            if case=="cross":
                db.execute("UPDATE docs SET project=substr(file,1,4) WHERE category='故障复盘'")
            records.append(row)
    summary={k:measure(records,k) for k in "ABCD"}
    summary["RD19-24"]=measure([r for r in records if r["split"]=="project_subset"],"D")
    failed=[r["id"] for r in records if r["D"]["status"]!=r["expected"] or r["D"]["code"]!=r["reason"]
            or any(not f.startswith(r["project"]+"-") for f in r["D"]["evidence"])]
    summary.update(failed=failed,mixed_top5=sum(r["A"]["mixed"] for r in records))
    for name,data in (("summary",summary),("cases",records)):
        (OUT/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2))
    if failed or len(records)!=300 or summary["D"]["false_pass"] or summary["D"]["recovered"]!=20:
        raise SystemExit("Business regression failed")

if __name__=="__main__":
    evaluate()
