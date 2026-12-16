"""Validate and format the evidence used in paper comparison results."""

from __future__ import annotations

import re
from unicodedata import normalize

from paper_agent import Evidence
from paper_visuals import VISION_KIND

CONDITION_LABELS = {
    "dataset": "数据集", "setting": "实验设置", "stage": "阶段", "horizon": "预测步长",
    "metric": "指标", "experiment": "实验组",
}
PROFILE_LABELS = {
    "task": "任务", "dataset": "数据集", "metric": "指标", "protocol": "实验协议",
    "aggregation": "统计口径", "setting": "实验设置", "stage": "阶段", "horizon": "预测步长",
    "experiment": "实验组",
}
ALIASES = {
    "metric": {"准确率": "accuracy", "classificationaccuracy": "accuracy", "诊断准确率": "accuracy",
               "分类准确率": "accuracy", "总体分类准确率": "accuracy", "识别准确率": "accuracy",
               "均方误差": "mse", "平均绝对误差": "mae"},
    "aggregation": {"average": "mean", "平均": "mean", "平均值": "mean"},
    "dataset": {"tennesseeeastmanprocess": "tep", "田纳西伊斯曼过程": "tep", "casewesternreserveuniversity": "cwru"},
    "experiment": {"主实验": "main", "完整模型": "main", "fullmodel": "main",
                   "消融": "ablation", "消融实验": "ablation", "基线": "baseline"},
    "setting": {"classimbalanced": "imbalanced", "classimbalance": "imbalanced", "类别不均衡": "imbalanced",
                "不平衡": "imbalanced", "不均衡": "imbalanced", "类别不平衡": "imbalanced",
                "snrsweep": "snrsweep", "varyingsnr": "snrsweep", "不同信噪比": "snrsweep",
                "按信噪比变化的抗噪实验": "snrsweep"},
}
MEAN_ACCURACY = {
    "meanaccuracy", "averageaccuracy", "meanclassificationaccuracy", "averageclassificationaccuracy",
    "平均准确率", "平均分类准确率", "平均诊断准确率", "平均识别准确率",
}
NUMBER = re.compile(r"(?<![\d.])[−-]?\d+(?:\.\d+)?(?!\d|\.\d)(?:\s*%)?")
MEASUREMENT = re.compile(
    r"(?<![\d.])[−-]?\d+(?:\.\d+)?(?!\d|\.\d)"
    r"\s*(?:hours?|minutes?|seconds?|ms|kHz|Hz|h|min|s|小时|分钟|毫秒|秒)"
    r"(?:\s*/\s*(?:year|年))?(?![a-z])",
    re.I,
)
HORIZON = re.compile(r"(?:预测步长|预测视界|\bhorizon)\s*(?:为|of|[:：=])?\s*(\d+)|"
                     r"(?<!\d)(\d+)\s*(?:步(?:长)?(?:预测)?|[- ]step\b)", re.I)
FULL_EXPERIMENT = re.compile(r"完整(?:的|模型|\s+[\w-])|主实验|\bfull (?:model|method)\b", re.I)
PROPOSED_EXPERIMENT = re.compile(r"两篇.{0,8}(?:提出|所提)的?(?:模型|方法)|\bproposed (?:model|method)\b", re.I)
ABLATION = re.compile(r"\bablation\b|消融|去掉|移除|\bw/o\b", re.I)
TABLE_CAPTION = re.compile(r"(?:\btable\s+(?:[ivxlcdm]+|\d+)\b|表\s*\d+)\s*[^\r\n]{0,100}", re.I)


def compact(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split()).replace("−", "-")


def label_key(value: str) -> str:
    return re.sub(r"[^\w]", "", compact(value)).replace("_", "")


def canonical(field: str, value: str) -> str:
    key = label_key(value)
    if field == "metric" and key in MEAN_ACCURACY:
        return "accuracy"
    if field == "stage" and (stage := re.fullmatch(r"(?:session|stage|第)?(\d+)(?:阶段|会话)?", key)):
        return str(int(stage[1]))
    if field == "horizon":
        if horizon := HORIZON.search(value):
            return str(int(horizon[1] or horizon[2]))
        if key.isdecimal():
            return str(int(key))
    return ALIASES.get(field, {}).get(key, key)


def attributes(value: object, fields: dict[str, str]) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {field: item.strip()[:120] for field in fields
            if isinstance(item := value.get(field), str) and item.strip()}


def requested_conditions(focus: str, raw: object) -> dict[str, str]:
    required = attributes(raw, CONDITION_LABELS)
    horizons = {str(int(match[1] or match[2])) for match in HORIZON.finditer(focus)}
    if len(horizons) == 1:
        horizon, = horizons
        if canonical("stage", required.get("stage", "")) == horizon and not re.search(
            rf"(?:第\s*{horizon}\s*(?:个)?\s*(?:增量)?(?:阶段|会话)|(?:stage|session)\s*{horizon}\b)", focus, re.I
        ):
            required.pop("stage", None)
        required["horizon"] = horizon
    if "experiment" not in required:
        if FULL_EXPERIMENT.search(focus) or (PROPOSED_EXPERIMENT.search(focus) and not ABLATION.search(focus)):
            required["experiment"] = "main"
    return required


def verify_quotes(quotes: object, evidence: dict[str, Evidence]) -> list[dict]:
    if not isinstance(quotes, list) or not 1 <= len(quotes) <= 4:
        return []
    sources = []
    for entry in quotes:
        if not isinstance(entry, dict):
            return []
        key, quote = entry.get("chunk_id"), entry.get("quote")
        if (not isinstance(key, str) or key not in evidence or not isinstance(quote, str)
                or not 6 <= len(compact(quote)) <= 700 or compact(quote) not in compact(evidence[key].text)):
            return []
        sources.append({"chunk_id": key, "page": evidence[key].page, "kind": evidence[key].kind,
                        "quote": quote.strip()})
    return sources


def table_caption(source: dict, evidence: dict[str, Evidence]) -> str:
    item = evidence[source["chunk_id"]]
    if item.kind in {"native_table", VISION_KIND}:
        return item.text.splitlines()[0]
    if item.kind != "text":
        return ""
    prefix, _, position = item.chunk_id.rpartition("-c")
    previous = evidence.get(f"{prefix}-c{int(position) - 1}") if position.isdecimal() else None
    # Allow the preceding chunk only on the same page. PDF text can flatten a
    # caption and its rows into adjacent snippets.
    leading = item.text
    if previous and previous.paper_id == item.paper_id and previous.page == item.page:
        leading = previous.text + "\n" + leading
    quote_position = compact(leading).rfind(compact(source["quote"]))
    captions = [match[0] for match in TABLE_CAPTION.finditer(leading)
                if len(compact(leading[:match.start()])) <= quote_position]
    return captions[-1] if captions else ""


def check_result(result: object, required: dict[str, str], evidence: dict[str, Evidence],
                 require_number: bool = False) -> tuple[dict | None, str]:
    if not isinstance(result, dict):
        return None, "缺少可核验的实验结果"
    profile = attributes(result.get("conditions"), PROFILE_LABELS)
    if label_key(profile.get("metric", "")) in MEAN_ACCURACY:
        profile.setdefault("aggregation", "平均")
    # Experiment provenance is checked against the cited context below.
    for field, expected in required.items():
        if field == "experiment" and field not in profile:
            continue
        actual = profile.get(field, "")
        if canonical(field, actual) != canonical(field, expected):
            return None, f"{CONDITION_LABELS[field]}需要匹配「{expected}」"
    sources = verify_quotes(result.get("quotes"), evidence)
    if not sources:
        return None, "原文摘录未能定位到检索片段"
    description = result.get("description")
    value = result.get("value")
    value = value.strip() if isinstance(value, str) else ""
    if value:
        value = normalize("NFKC", value)
        pattern = MEASUREMENT if MEASUREMENT.fullmatch(value) else NUMBER
        if (not pattern.fullmatch(value) or
                compact(value) not in {compact(match.group()) for source in sources
                                       for match in pattern.finditer(normalize("NFKC", source["quote"]))}):
            return None, "数值未出现在原文摘录中"
    elif require_number:
        return None, "未找到匹配条件下的指标数值"
    if not isinstance(description, str) or not description.strip():
        return None, "缺少对应结果的说明"
    if canonical("experiment", required.get("experiment", "")) == "main":
        # Use wording attached to the result and actual table captions. A page can
        # mention ablations in unrelated prose, so avoid classifying the whole page.
        captions = [table_caption(source, evidence) for source in sources]
        if ABLATION.search(" ".join([description, profile.get("setting", ""), *captions])):
            return None, "所问为完整模型或主实验，引用来自消融结果"
    return {"conditions": profile, "value": value, "description": description.strip()[:260],
            "sources": sources}, ""


def select_measurement(records: list[dict], focus: str, selected: object) -> int | None:
    if len(records) == 1:
        return 0
    # An explicitly mentioned result takes precedence over another experiment in
    # the same paper. Limit this rule to percentages to avoid matching a stage.
    values = {compact(match[0]) for match in NUMBER.finditer(normalize("NFKC", focus)) if "%" in match[0]}
    matches = [i for i, record in enumerate(records) if compact(record["value"]) in values]
    if len(matches) == 1:
        return matches[0]
    if type(selected) is int and 0 <= selected < len(records) and (not matches or selected in matches):
        return selected
    return None


def comparison_verdict(rows: list[dict]) -> dict:
    profiles = []
    for row in rows:
        result = row["cells"]["results"]
        records = result.get("measurements", [])
        selected = result.get("comparison_index", 0 if len(records) == 1 else None)
        if type(selected) is int and 0 <= selected < len(records):
            profiles.append(records[selected]["conditions"])
    differences = []
    for field, label in PROFILE_LABELS.items():
        if field == "experiment":
            continue
        values = [profile[field] for profile in profiles if field in profile]
        if len({canonical(field, value) for value in values}) > 1:
            differences.append(f"{label}分别为{'、'.join(dict.fromkeys(values))}")
    if differences:
        return {"status": "different_conditions", "text": "条件不同，不能直接排名。" + "，".join(differences) + "。"}
    required = ("task", "dataset", "metric", "protocol", "aggregation")
    if len(profiles) == len(rows) and all(all(field in profile for field in required) for profile in profiles):
        return {"status": "comparable", "text": "已核对的任务、数据集、指标、实验协议和统计口径一致，可以按该指标比较。"}
    return {"status": "insufficient_evidence", "text": "证据不足，无法确认各论文的实验条件和统计口径一致。"}
