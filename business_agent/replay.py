"""A self-contained, read-only replay of actual local runs, independent of the server."""
from html import escape
from contextlib import closing
from .store import connect,seed,rows,OUT
from .engine import run
from .rules import NAMES
from .gateway import Library

def render():
    lib=Library()
    with closing(connect(":memory:")) as db:
        seed(db)
        data=[]
        for x in rows(db,"SELECT id FROM orders ORDER BY id"):
            data.append(run(db,lib,x["id"]))
        for fault in ("timeout","outage","retrieval"):
            data.append(run(db,lib,"WO-2026-002",fault=fault))
    chunks=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NACC · 工单核验回放</title><style>
body{margin:auto;max-width:1040px;background:#eef3f5;color:#1b3441;font:15px/1.7 "Microsoft YaHei",sans-serif;padding:20px}
header{background:#123847;color:#fff;padding:26px;border-radius:14px}h1,h2,p{margin:6px 0}header b{color:#7de6cc}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}a{color:#00685e;text-decoration:none;background:white;padding:6px 12px;border-radius:6px}
section{background:white;border-radius:12px;margin:16px 0;padding:24px}small{color:#476571}summary{color:#007366;cursor:pointer;padding:6px 0}
strong{color:#00776a}aside{border-left:4px solid #07937e;background:#edf8f6;padding:12px;margin:14px 0}
table{width:100%;text-align:left;font-size:14px;overflow-wrap:anywhere}td,th{border-bottom:1px solid #dae4e5;padding:6px}
@media print{section{break-before:page}nav{display:none}}</style>
<header id="top"><b>NACC　 /　 单机验收</b><h1>工单核验与异常回放</h1>
14 张合成工单 · 3 次故障注入 · 本页只读。选择编号查看执行结果，展开证据与轨迹可核对原因。</header><nav>''']
    names={"timeout":"短暂超时","outage":"持续故障","retrieval":"检索降级"}
    for i,r in enumerate(data):
        title=names.get(r["simulation"],r["wo"][-3:])
        chunks.append(f'<a href="#r{i}">{title}</a>')
    chunks.append("</nav>")
    for i,r in enumerate(data):
        d=r["data"]
        eq=d["get_equipment"][0]
        chunks.append(f"""<section id="r{i}"><a style="float:right" href="#top">返回目录 ↑</a>
        <small>{r['wo']}　·　{eq['title']}　·　{eq['device']}　{names.get(r['simulation'],'')}</small>
        <h2>{eq['kind']}　{r['label']}</h2>{escape(d['get_work_order'][0]['description'])}
        <aside><strong>{r['code']}</strong>　{escape(r['reason'])}<p>{escape(r['advice'])}</p></aside>""")
        if d.get("get_repair"):
            a=d["get_repair"][0]
            chunks.append(f"<p>维修记录　{a['finished']}　{escape(a['action'])}</p>")
        for x in d.get("get_inspection",[]):
            chunks.append(f"<p>复测　{x['device']}　{x['mode']}　{x['measured']}　{x['version']}　召回 {x['recall'] if x['recall'] is not None else '缺失'}%　误报 {x['alarms']} 次　漏检 {x['miss']}%</p>")
        for c in r["checks"]:
            chunks.append(f"<p>{c['name']}　{c['value']}　要求 {c['rule']}　{'通过' if c['ok'] else '未通过'}</p>")
        for k,a in r["evidence"].items():
            if a:
                chunks.append(f"<details><summary>{NAMES[k]}　{escape(a['value'])}</summary><small>{escape(a['file'])} · 第 {a['page']} 页</small><p>{escape(a['quote'])}</p></details>")
        chunks.append('<details open><summary>逐步执行轨迹</summary><table><tr><th>步骤</th><th>工具</th><th>结果</th><th>毫秒</th></tr>')
        for x in r["trace"]:
            chunks.append(f"<tr><td>{x['step']}</td><td>{x['tool']} {x.get('args',{}).get('field','')}</td><td>{x['status']}</td><td>{x['ms']}</td></tr>")
        chunks.append("</table></details></section>")
    chunks.append("</html>")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"NACC-工单回放.html").write_text("".join(chunks),encoding="utf8")
if __name__=="__main__":
    render()
