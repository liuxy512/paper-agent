"""Fail closed. Historical evidence never supplies a new measurement."""
import math
from datetime import datetime
from .gateway import FIELDS

STATUS = {"pass":"建议关单","reject":"复测未达标","missing":"退回补充","review":"人工复核"}
NAMES = dict(baseline="历史召回率", gap="待验证项", cause="误报关联因素", action="历史整改方案")

def decision(status, code, reason, advice, checks=None):
    return dict(status=status, label=STATUS[status], code=code, reason=reason, advice=advice, checks=checks or [])

def verify(data, evidence):
    o = data["get_work_order"][0]
    devices, repairs, rules = (data[k] for k in ("get_equipment","get_repair","get_rules"))
    tests = data["get_inspection"]
    if len(devices)!=1 or devices[0]["project"]!=o["project"] or devices[0]["device"]!=o["device"]:
        return decision("review","DEVICE","设备与项目归属不一致","用设备台账核对项目和设备编号。")
    eq=devices[0]
    if len(rules)!=1 or rules[0]["version"]!=o["version"] or rules[0]["project"]!=o["project"]:
        return decision("review","RULE","未找到唯一适用的验收规则","请主管确认规则版本和适用项目。")
    if not repairs or not repairs[0]["finished"] or not repairs[0]["action"]:
        return decision("missing","REPAIR","缺少整改凭据","补充维修时间和处理记录。")
    repair=repairs[0]
    if any(x["device"]!=o["device"] or x["wo"]!=o["id"] for x in [repair,*tests]):
        return decision("review","DEVICE","维修或复测设备与申请不符","核实报告所载设备编号，禁止跨设备引用。")
    if len(tests)>1:
        return decision("review","CONFLICT","存在多条复测结果，不能确定权威记录","核对各次复测时间、原件与签发版本。")
    missing=[NAMES[k] for k in FIELDS if not evidence.get(k)]
    if missing:
        return decision("missing","EVIDENCE","缺少"+"、".join(missing),"核对文档归属，补交本项目原始资料后重验。")
    if repair["action"]!=evidence["action"]["value"]:
        return decision("review","ACTION","维修记录与历史方案不一致","请工程师说明替代方案及其验证依据。")
    if not tests:
        return decision("missing","NO_TEST","未找到整改后的复测报告",
                        f"补交{eq['target']}复测报告，保持原阈值，记录召回率、误报次数和漏检率。")
    t,r=tests[0],rules[0]
    if any(v is None or v=="" for v in t.values()):
        return decision("missing","FIELD","复测字段缺失","补齐 "+"、".join(k for k,v in t.items() if v is None or v==""))
    if t["version"]!=r["version"] or t["mode"]!=eq["target"]:
        return decision("review","SCOPE","复测版本或工况不适用",f"核实规则 {r['version']} 和工况 {eq['target']}。")
    try:
        if datetime.fromisoformat(t["measured"])<=datetime.fromisoformat(repair["finished"]):
            return decision("missing","STALE","复测时间未晚于维修完成时间","补交本次维修完成后的测试记录。")
    except (TypeError,ValueError):
        return decision("review","TIME","时间格式无法比较","核对时间戳及时区。")
    def valid(x, count=False):
        if count:
            return type(x)==int and x>=0
        return type(x) in (int,float) and math.isfinite(x) and 0<=x<=100
    if not all(valid(obj[k],k in ("alarms","max_alarms")) for obj,keys in
               ((t,("recall","alarms","miss")),(r,("min_recall","max_alarms","max_miss"))) for k in keys):
        return decision("review","RANGE","验收阈值或测量值越界","核对单位、字段类型和原始记录。")
    if abs(t["recall"]+t["miss"]-100)>0.01:
        return decision("review","METRICS","同一正样本集的召回率和漏检率不互补","核对统计口径与样本总数。")
    checks=[]
    for label, value, sign, limit, unit in (
        ("召回率",t["recall"],"≥",r["min_recall"],"%"),
        ("误报次数",t["alarms"],"≤",r["max_alarms"]," 次"),
        ("漏检率",t["miss"],"≤",r["max_miss"],"%")):
        checks.append(dict(name=label, value=f"{value:g}{unit}", rule=f"{sign} {limit:g}{unit}",
                           ok=value>=limit if sign=="≥" else value<=limit))
    bad = [c["name"]+" "+c["value"]+"，要求 "+c["rule"] for c in checks if not c["ok"]]
    if bad:
        return decision("reject","LIMIT","；".join(bad),"复查"+evidence["cause"]["value"]+"及整改记录，在相同工况下复测。",checks)
    return decision("pass","OK","设备、整改依据与复测指标符合演示规则","提交主管审批。系统未执行关单。",checks)
