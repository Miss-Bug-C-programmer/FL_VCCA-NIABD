"""Render v5-style tables with separate endpoints and paired comparisons."""
from __future__ import annotations

import csv
from pathlib import Path


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _measure(row, prefix, unit, *, delta=False):
    value = float(row[f"{prefix}_mean_{unit}"])
    sd = row[f"{prefix}_sd_{unit}"]
    value = f"{value:+.2f}" if delta else f"{value:.2f}"
    return f"{value} ± {float(sd):.2f}" if sd else value


def render_report(directory: Path, protocol: dict) -> None:
    p = protocol["protocol"]
    attacks = protocol["attacks"]
    names = {"badnets": "BadNets", "dba": "DBA", "blend": "Blend", "dynamic": "Dynamic"}
    formal = p["scale"] == "formal"
    lines = ["# E8 · FedKIND 与训练后净化", ""]
    if not formal:
        lines.extend(["**流程验证数据，不能作为论文对照结论。**", ""])
    lines += [f"运行规模为 {p['scale']}，共 {p['rounds']} 轮、{p['clients']} 个客户端。"
              + "种子为 " + "、".join(map(str, protocol["seeds"])) + "。",
              "", "TA 和 AA 以百分数表示。多种子结果列出均值 ± 样本标准差。"
              "ΔAA 为对照减 FedKIND，ΔTA 为 FedKIND 减对照，单位均为百分点。正值有利于 FedKIND。"
              "宏平均在每个种子内对所选攻击等权计算。", ""]
    matched = directory / "matched"
    scores = _read(matched / "method_summary.csv")
    pairs = _read(matched / "paired_summary.csv")
    live = _read(directory / "online_window" / "method_summary.csv")

    def table(rows, period):
        index = {(r["method"], r["attack"]): r for r in rows if r["period"] == period}
        cols = [f"{names[a]} {metric}" for a in attacks for metric in ("TA ↑", "AA ↓")]
        lines.extend(["| 方法 | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)])
        for method in dict.fromkeys(k[0] for k in index):
            vals = [_measure(index[method, a], m, "pct") for a in attacks for m in ("ta", "aa")]
            lines.append("| " + method + " | " + " | ".join(vals) + " |")
        lines.append("")

    for period in [f"R{p['rounds']}", f"R{p['end']}", "R21-50"]:
        if not any(r["period"] == period for r in scores):
            continue
        title = {f"R{p['rounds']}": "训练结束", f"R{p['end']}": "投毒结束",
                 "R21-50": "逐快照独立净化的窗口均值"}[period]
        lines.extend([f"## {period} · {title}", ""])
        table(scores, period)
        lines.extend(["| 对照 | 攻击 | ΔAA | ΔTA | AA 胜 / 平 / 负 | 反演失败 / 净化总数 |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in pairs:
            if row["period"] != period or not row["comparator"].startswith("FD-Mean+FedPurify"):
                continue
            a = row["attack"]
            if a == "MACRO" and len(attacks) == 1:
                continue
            counts = " / ".join(row[k] for k in ("aa_wins", "aa_ties", "aa_losses"))
            lines.append(f"| {row['comparator']} | {names.get(a, '宏平均')} | "
                         f"{_measure(row, 'delta_aa', 'pp', delta=True)} | "
                         f"{_measure(row, 'delta_ta', 'pp', delta=True)} | "
                         f"{counts} | {row['inversion_failures']} / {row['purifications']} |")
        lines.append("")
    if any(int(r["inversion_failures"]) for r in pairs):
        lines.extend(["部分反演未得到有效非零解。表中保留这些运行，解释差值时需同时说明失败次数。", ""])
    lines.extend(["## 训练期间的在线模型", "",
                  "各行只统计实际参与训练的学生。训练后的独立净化副本未回写。", ""])
    for period in dict.fromkeys(r["period"] for r in live):
        lines += [f"### {period}", ""]
        table(live, period)
    lines.extend(["## 解释范围", "",
                  "主要对照采用训练结束时的同轮模型。投毒结束时的比较及逐轮净化均为补充分析。"
                  "代码配置给定目标类 0。正文和附录配置使用类别扫描。"
                  "净化过程使用合成输入。FD 训练阶段各组共用带标签代理集。", ""])
    (directory / "E8_results.md").write_text("\n".join(lines), encoding="utf-8")
