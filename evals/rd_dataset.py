"""Build a reproducible fictional R&D corpus and its page-level annotations."""

import argparse
import json
from pathlib import Path

from paper_workbench.text_source import text_pdf


# Each equipment family has distinct test protocols and common confounding signals.
EQUIPMENT = (
    ("滚动轴承", "外圈点蚀", "变转速阶次跟踪", "安装共振", "重新紧固传感器"),
    ("齿轮箱", "齿面剥落", "啮合频率边带", "负载切换瞬态", "按稳态窗口分段"),
    ("离心泵", "汽蚀", "入口压力和宽带振动", "旁路阀波动", "复核阀开度记录"),
    ("感应电机", "匝间短路", "负序电流特征", "供电电压不平衡", "同步采集三相电压"),
    ("工业风机", "转子不平衡", "一倍频相位跟踪", "叶片积灰", "逐叶复核配重"),
    ("螺杆压缩机", "转子摩擦", "振动包络和排气温度", "冷启动温升", "增加热稳定后复测"),
)
PROJECTS = (
    ("岚桥", "恒川", "泽栖", "松浦"), ("青峡", "溪潮", "凌渚", "望潮"),
    ("汀洲", "星汐", "白渡", "泽湾"), ("澄岭", "青岑", "云堤", "南陂"),
    ("风垭", "雾岭", "溪原", "白竹"), ("曜谷", "栖岩", "苍湾", "澄屿"),
)
SETTINGS = (
    ("冷启动", "热稳态", "同工况重复三次"),
    ("低负载", "额定负载", "分重启批次留出验证"),
    ("空载巡检", "高负载", "按设备序列号留出验证"),
    ("恒速运行", "变转速", "按工况留出验证"),
)


def records(number: int, project: str, equipment: tuple[str, ...], setting: tuple[str, ...]):
    device, fault, method, confounder, action = equipment
    pilot, target, split = setting
    window = (number % 8 + 4) * 1024
    frequency = 12_800 if number % 2 else 25_600
    score = f"{84 + number * 0.37:.2f}%"
    false_alarms = 3 + number % 6
    protocol_anchor = f"验证划分采用{split}"
    score_anchor = f"正式验证的故障识别召回率为 {score}"
    method_anchor = f"评审同意采用{method}"
    open_anchor = f"待验证项为{confounder}下的误报边界"
    cause_anchor = f"误报警与{confounder}有关"
    action_anchor = f"复盘决定{action}"
    heading = f"合成演示资料｜研发项目 {project}｜{device} {fault}｜内部演练"
    yield "试验记录", (
        f"{heading}\n采样与划分\n试验台以{pilot}为调参数据，{target}为正式验证工况。"
        f"\n采样频率 {frequency} Hz，窗口 {window} 点。{protocol_anchor}，同一批样本只进入一个集合。",
        f"{heading}\n正式结果\n{score_anchor}，误报警 {false_alarms} 次。"
        f"\n调参阶段的训练准确率为 99.20%，适用范围为{pilot}，只记录训练收敛情况。",
    ), (
        (f"{project}项目的{device}正式测试是怎么划分训练与验证样本的？", protocol_anchor),
        (f"{project}在{target}下对{fault}的漏检表现如何？找正式验证的识别召回。", score_anchor),
    )
    yield "方案评审", (
        f"{heading}\n技术路线\n{method_anchor}，先在{target}上验证{fault}识别。"
        "\n单纯使用训练准确率的方案仍处于备选阶段。",
        f"{heading}\n评审缺口\n{open_anchor}。要求下一轮留出该条件单独验证。"
        f"\n本次确认的范围为{target}，调参工况{pilot}不纳入验收统计。",
    ), (
        (f"{project}做{device}{fault}时，评审最后确定用什么信号或算法特征？", method_anchor),
        (f"{project}方案评审后还有哪种情况下的报警质量没有覆盖？", open_anchor),
    )
    yield "故障复盘", (
        f"{heading}\n异常定位\n{target}复测发现部分无故障窗口也触发报警。{cause_anchor}。"
        "\n复核后保留原始信号和试验日志，供后续回归对照。",
        f"{heading}\n整改与复测\n{action_anchor}，然后复跑{target}留出集。"
        "\n复测保留整改前的报警阈值作为对照，记录误报警次数和漏检率。",
    ), (
        (f"{project}的{device}在复盘时，正常样本触发告警追溯到了什么因素？", cause_anchor),
        (f"{project}复测前，故障复盘要求先做什么整改操作？", action_anchor),
    )


def build(output: Path) -> dict:
    pdfs = output / "pdfs"
    pdfs.mkdir(parents=True, exist_ok=True)
    cases = []
    for family, variants in enumerate(PROJECTS):
        for configuration, project in enumerate(variants):
            number = family * len(SETTINGS) + configuration + 1
            for category, pages, questions in records(number, project, EQUIPMENT[family], SETTINGS[configuration]):
                title = f"RD{number:02d}-{project}-{category}"
                filename = f"{title}.pdf"
                target = pdfs / filename
                content = text_pdf(title, "\f".join(pages))
                if target.exists():
                    if target.read_bytes() != content:
                        raise ValueError(f"请指定新输出目录，已有不同内容的文件：{filename}")
                else:
                    target.write_bytes(content)
                for page, (question, anchor) in enumerate(questions, 1):
                    cases.append({"id": f"RD{len(cases) + 1:03d}", "paper": filename, "page": page,
                                  "question": question, "anchor": anchor, "category": category, "project": project})
    manifest = {"synthetic": True, "equipment_families": len(EQUIPMENT), "projects": sum(map(len, PROJECTS)),
                "documents": len({case["paper"] for case in cases}), "annotated_pages": len(cases), "cases": len(cases)}
    for filename, value in (("manifest.json", manifest), ("cases.json", cases)):
        (output / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.output), ensure_ascii=False))
