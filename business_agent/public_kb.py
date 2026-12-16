"""Curated public engineering references. Never used as a work-order measurement."""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass,replace
from hashlib import sha256
import json
import re
import sqlite3
from datetime import datetime
from urllib.parse import urlsplit
from .store import OUT,connect,rows
from paper_qdrant import QdrantConfig,QdrantIndex
from paper_vectors import DEFAULT_DENSE_MODEL

BATCH=OUT/"public-20261212"
SCHEMA="""
CREATE TABLE IF NOT EXISTS public_docs(
 id TEXT PRIMARY KEY,title TEXT NOT NULL,zh TEXT NOT NULL,category TEXT NOT NULL,kind TEXT NOT NULL,
 url TEXT UNIQUE NOT NULL,pagecount INTEGER,agency TEXT NOT NULL,accessed TEXT,digest TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS public_pages(
 doc TEXT REFERENCES public_docs(id), page INTEGER, body TEXT NOT NULL, PRIMARY KEY(doc,page));
CREATE TABLE IF NOT EXISTS public_chunks(
 id TEXT PRIMARY KEY,doc TEXT,page INTEGER,body TEXT, FOREIGN KEY(doc,page) REFERENCES public_pages(doc,page));
CREATE VIRTUAL TABLE IF NOT EXISTS public_fts USING fts5(id UNINDEXED,headline,body);
CREATE TABLE IF NOT EXISTS public_index(tag TEXT PRIMARY KEY,collection TEXT,n INTEGER);
"""
HOSTS={"www.energy.gov","energy.gov","www1.eere.energy.gov","ntrs.nasa.gov"}

def grams(q):
    return [s[i:i+2] for s in re.findall(r"[一-龥]+",q) for i in range(len(s)-1)]

def chunks(text):
    clean=re.sub(r"\S+@\S+|https?://\S+|www\.\S+", " ",text)
    clean=re.sub(r"\s+"," ",clean).strip()
    if sum(c.isalpha() for c in clean)<65:
        return
    words=clean.split()
    for start in range(0,len(words),155):
        piece=" ".join(words[start:start+180])
        if len(piece)>=85:
            yield piece
        if start+180>=len(words):
            break

def backup(db):
    target=OUT/("before-public-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".sqlite3")
    with closing(sqlite3.connect(target)) as dest:
        db.backup(dest)
    print("backup",target,flush=True)

def ingest(db,batch=BATCH,expected=128):
    paths=sorted(batch.glob("*.json"))
    if len(paths)!=expected:
        raise ValueError(f"资料包缺失 {len(paths)}/{expected}")
    db.executescript(SCHEMA)
    added=0
    with db:
        for path in paths:
            record=json.loads(path.read_text(encoding="utf8"))
            uid=record["id"]
            url=urlsplit(record["url"])
            if (url.scheme!="https" or url.netloc not in HOSTS or uid!=path.stem or
                not re.fullmatch(r"(DOE|NTRS)-[A-Z][0-9]+",uid)):
                raise ValueError(path.name)
            pages=record["pages"]
            content=" ".join(v for _,v in pages)
            digest=sha256(re.sub(r"\W","",content.lower()).encode()).hexdigest()
            if not pages or len(content)<250:
                raise ValueError("Empty extracted text: "+uid)
            existing=rows(db,"SELECT * FROM public_docs WHERE id=? OR url=? OR digest=?",uid,record["url"],digest)
            if existing:
                if len(existing)!=1 or existing[0]["digest"]!=digest:
                    raise ValueError("Conflicting document revision: "+uid)
                print("unchanged",uid,existing[0]["id"])
                continue
            db.execute("INSERT INTO public_docs VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (*(record[k] for k in ("id","title","zh","category","kind","url","pagecount","agency","accessed")),digest))
            count=0
            for page,body in pages:
                if not (page==0 and record["kind"]=="报告摘要" or 1<=page<=record["pagecount"]):
                    raise ValueError(uid)
                db.execute("INSERT INTO public_pages VALUES(?,?,?)",(uid,page,body))
                for n,piece in enumerate(chunks(body)):
                    key=f"{uid}-p{page}-{n}"
                    db.execute("INSERT INTO public_chunks VALUES(?,?,?,?)",(key,uid,page,piece))
                    headline=record["title"]+" "+" ".join(grams(record["zh"]))
                    db.execute("INSERT INTO public_fts VALUES(?,?,?)",(key,headline,piece))
                    count+=1
            if count==0:
                raise ValueError(uid+" no searchable chunks")
            added+=1
    print("added",added,flush=True)

@dataclass(frozen=True)
class Passage:
    chunk_id:str
    text:str

SQL="""SELECT c.id AS cid,c.page,c.body,d.id,d.zh,d.title,d.url,d.agency,d.category,d.kind
 FROM public_chunks c JOIN public_docs d ON d.id=c.doc ORDER BY c.id"""

def passages(records):
    return tuple(Passage(r["cid"],r["zh"]+" | "+r["title"][:115]+"\n"+r["body"]) for r in records)

def fingerprint(units):
    return sha256(b"".join(sha256((c.chunk_id+"\0"+c.text).encode()).digest() for c in units)).hexdigest()

def index_public(db):
    units=passages(rows(db,SQL))
    if not units:
        raise ValueError("No public documents")
    tag=fingerprint(units)
    conf=QdrantConfig.from_env()
    if not conf or conf.url!="http://127.0.0.1:6333":
        raise ValueError("Use the dedicated local Qdrant instance")
    name="nacc_public_"+tag[:16]
    remote=QdrantIndex(replace(conf,collection=name),DEFAULT_DENSE_MODEL,units)
    print(name,len(units),flush=True)
    remote.prepare()
    if remote.status!="ready":
        raise RuntimeError(remote.status)
    info=remote.request("GET")
    if info["points_count"]!=len(units):
        raise ValueError("Incomplete vector collection")
    with db:
        db.execute("INSERT OR REPLACE INTO public_index VALUES(?,?,?)",(tag,name,len(units)))
    print("vector index",name,len(units),info["status"],flush=True)

def counts(db):
    return {t:db.execute("SELECT count(*) FROM "+t).fetchone()[0] for t in
            ("orders","docs","public_docs","public_pages","public_chunks","public_fts")}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ingest",action="store_true")
    p.add_argument("--vectors",action="store_true")
    opts=p.parse_args()
    with closing(connect()) as db:
        if opts.ingest:
            backup(db)
            ingest(db)
        print(counts(db),flush=True)
        if opts.vectors:
            index_public(db)
        print(rows(db,"SELECT kind,count(*) n FROM public_docs GROUP BY kind"))

if __name__=="__main__":
    main()
