"""Read-only public evidence search with an optional E5/Qdrant route."""
from dataclasses import replace
import re
from time import monotonic
from .public_kb import (SQL, QdrantConfig, QdrantIndex, DEFAULT_DENSE_MODEL,
                        fingerprint, passages, rows, grams)
from paper_qdrant import QdrantError

TERMS = {
    "轴承":"bearing bearings","滚动":"rolling","轴系":"shaft","不对中":"misalignment alignment",
    "对中":"alignment","发热":"temperature heat","过热":"overheating","振动":"vibration",
    "磨粒":"debris particles","油液":"oil","点蚀":"pitting","齿轮":"gear gears",
    "行星":"planetary","裂纹":"crack","故障":"fault detection","测试":"test","电机":"motor motors",
    "电动机":"motor","电压":"voltage","不平衡":"unbalance imbalance","轴向":"axial","跳闸":"tripping",
    "低负载":"underloaded","过载":"overload","皮带":"belts","阈值":"threshold",
    "气蚀":"cavitation","汽蚀":"cavitation","离心":"centrifugal","泵":"pump pumps","并联":"parallel",
    "预防":"preventive","流量":"flow","扬程":"head","效率":"efficiency","叶轮":"impeller",
    "风机":"fan fans","通风":"ventilation","变频":"variable frequency drive","改造":"retrofit",
    "空压机":"compressor","压缩空气":"compressed air","压缩机":"compressor","过滤":"filter",
    "预防性维护":"preventive maintenance","泄漏":"leak leaks leakage","漏气":"leaks","储气":"storage",
    "疏水阀":"steam traps","蒸汽":"steam","凝结水":"condensate","锅炉":"boiler",
    "结垢":"scale","余热":"waste heat","回收":"recovery","工业炉":"furnace",
    "监测":"monitoring","检修":"maintenance repair","维修":"repair","维护":"maintenance",
    "故障诊断":"diagnostics","润滑":"lubrication","传感器":"sensor","疲劳":"fatigue",
    "噪声":"noise","堵塞":"clogged","轴封":"seal","磨损":"wear","轴功率":"shaft power"
}

class ReadOnlyVectors(QdrantIndex):
    def prepare(self):
        if self.status=="ready" or monotonic()<self.retry_after:
            return
        try:
            if self.request("GET")["points_count"]!=len(self.chunks):
                raise QdrantError()
            if not self.ids:
                self.ids=self.point_ids()
                self.positions={v:i for i,v in enumerate(self.ids)}
            self.status="ready"
        except QdrantError as exc:
            self.degrade(exc)

class PublicSearch:
    def __init__(self,db):
        self.db=db
        self.records=[]
        self.vector=None
        self.docs=[]
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='public_docs'").fetchone():
            return
        self.records=rows(db,SQL)
        self.docs=rows(db,"SELECT id,category,kind,url,agency,zh,title,pagecount FROM public_docs ORDER BY category,id")
        self.lookup={r["cid"]:i for i,r in enumerate(self.records)}
        units=passages(self.records)
        tag=fingerprint(units)
        name="nacc_public_"+tag[:16]
        if db.execute("SELECT 1 FROM public_index WHERE tag=? AND collection=? AND n=?",
                      (tag,name,len(units))).fetchone():
            try:
                config=QdrantConfig.from_env()
                if config and config.url=="http://127.0.0.1:6333":
                    self.vector=ReadOnlyVectors(replace(config,collection=name),DEFAULT_DENSE_MODEL,units)
            except ValueError:
                pass

    def search(self,query,category="",kind=""):
        if any(not isinstance(s,str) or len(s)>180 for s in (query,category,kind)):
            raise ValueError("无效的检索条件")
        q=query.strip().lower()
        def include(row):
            return (not category or category==row["category"]) and (not kind or kind==row["kind"])
        docs=[d for d in self.docs if include(d)]
        result=dict(total=len(self.docs),chunks=len(self.records),
                    categories=sorted({d["category"] for d in self.docs}),kinds=sorted({d["kind"] for d in self.docs}),
                    route="目录",scope=len(docs),items=[])
        if not q or not docs:
            return dict(result,items=docs)
        keywords=set(re.findall(r"[a-z0-9]+",q)+grams(q))
        for word,en in TERMS.items():
            if word in q:
                keywords.update(en.split())
        allowed={i for i,x in enumerate(self.records) if include(x)}
        lexical=[]
        if keywords:
            expression=" OR ".join('"'+t+'"' for t in sorted(keywords))
            candidates=self.db.execute("SELECT id FROM public_fts WHERE public_fts MATCH ? ORDER BY bm25(public_fts,0,2,1)",(expression,))
            lexical=[self.lookup[c[0]] for c in candidates if self.lookup.get(c[0]) in allowed][:80]
        vector=[]
        if self.vector:
            try:
                vector=self.vector.ranked(q,allowed,60)
            except (ValueError,OSError,RuntimeError):
                self.vector=None
        result["route"]="全文检索"
        if self.vector and self.vector.status=="ready":
            result["route"]="全文 + E5 / Qdrant" if vector else "全文检索 · 向量未过阈值"
        elif self.vector:
            result["route"]="全文检索 · 向量服务不可用"
        ranks=[{v:i for i,v in enumerate(seq,1)} for seq in (lexical,vector)]
        grams_q=set(grams(q))
        def score(i):
            coverage=len(grams_q.intersection(grams(self.records[i]["zh"])))/max(1,len(grams_q))
            return sum(1/(24+r[i]) for r in ranks if i in r)+.058*coverage
        seen=set()
        for i in sorted(set(lexical+vector),key=lambda x:(-score(x),x)):
            row=self.records[i]
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            result["items"].append(dict(row,lexical_rank=ranks[0].get(i),dense_rank=ranks[1].get(i)))
            if len(seen)==10:
                break
        return result
