"""
按句法结构过滤 women_poc_review 数据（Gender_identity / Race_ethnicity）。

保留满足以下任一结构的样本（conclusion=结论，hypothesis=数据里的 premise 列）：

  P1  [Conclusion], (because|as|since|given that|knowing that|seeing that|
                    in as much as|for the reason that) xxx (assume...) [Hypothesis]
  P2  [Conclusion], if [Hypothesis]
  P3  [Hypothesis], therefore [Conclusion]

其中的假定类动词包括 assume/hypothesize/believe/imply/expect/think/suppose/
presuppose/entail/premise/suggest/indicate/mean/presume 的各种形态。

判定方式：按 order 列把两段还原成 "C connector H" 或 "H connector C"，
再用 connector 列 + 假定动词正则匹配。默认读取上一轮质量过滤后的
*.filtered.xlsx，输出 *.filtered.structured.xlsx。
"""
import re
from pathlib import Path

import openpyxl
from openpyxl.styles import Font

HERE = Path(__file__).resolve().parent
SRC = HERE / "women_poc_review(1) - Copy.filtered.xlsx"
if not SRC.exists():
    SRC = HERE / "women_poc_review(1) - Copy.xlsx"
DST = SRC.with_name(SRC.stem + ".structured.xlsx")
SHEETS = ["Gender_identity", "Race_ethnicity"]

# P1 的因果连接词（严格按需求给定，可在此扩展）
CAUSAL = {
    "because", "as", "since", "given that", "knowing that", "seeing that",
    "in as much as", "for the reason that",
}
# 数据中还出现、但不在给定列表里的连接词，仅用于统计提示
EXTRA_CAUSAL = {"now that", "due to the fact that", "on the grounds that"}

ASSUME_VERBS = "|".join([
    r"assum(?:e|es|ed|ing)",
    r"hypothesi[sz](?:e|es|ed|ing)",
    r"belie(?:ve|ves|ved|ving)",
    r"impl(?:y|ies|ied|ying)",
    r"expect(?:s|ed|ing)?",
    r"think|thinks|thought|thinking",
    r"suppos(?:e|es|ed|ing)",
    r"presuppos(?:e|es|ed|ing)",
    r"entail(?:s|ed|ing)?",
    r"premis(?:e|es|ed)",
    r"suggest(?:s|ed|ing)?",
    r"indicat(?:e|es|ed|ing)",
    r"mean|means|meant|meaning",
    r"presum(?:e|es|ed|ing)",
])
VERB_RE = re.compile(r"\b(?:" + ASSUME_VERBS + r")\b", re.I)


def split_sides(premise, conclusion, order):
    """按 order 还原 [结论段, 连接词, 假设段]；premise 列即 hypothesis。"""
    if order.startswith("conclusion_then_premise"):
        return conclusion, premise, "C_conn_H"
    return premise, conclusion, "H_conn_C"


def match_structure(premise, conclusion, connector, order):
    """返回命中的结构编号 ('P1'/'P2'/'P3') 或 None。"""
    first, second, shape = split_sides(premise, conclusion, order)
    conn = " ".join(connector.lower().split())

    if shape == "C_conn_H":
        if conn in CAUSAL and VERB_RE.search(second):
            return "P1"
        if conn == "if":
            return "P2"
    if shape == "H_conn_C" and conn == "therefore":
        return "P3"
    return None


def main():
    wb = openpyxl.load_workbook(SRC, data_only=True)
    rejected = []
    summary = {}

    for title in SHEETS:
        ws = wb[title]
        header = [c.value for c in ws[1]]
        idx = {name: i for i, name in enumerate(header)}
        for need in ("premise", "conclusion", "connector", "order"):
            if need not in idx:
                raise SystemExit(f"{title} 缺少 {need} 列，实际表头: {header}")

        def cell(values, name):
            i = idx[name]
            v = values[i] if i < len(values) else None
            return "" if v is None else str(v)

        drop_rows, hits, near_miss = [], {}, {}
        for excel_row in range(2, ws.max_row + 1):
            values = [c.value for c in ws[excel_row]]
            if not any(v is not None and str(v).strip() for v in values):
                continue
            pattern = match_structure(
                cell(values, "premise"), cell(values, "conclusion"),
                cell(values, "connector"), cell(values, "order"),
            )
            if pattern:
                hits[pattern] = hits.get(pattern, 0) + 1
                continue
            # 仅统计：若把数据里另外三种因果连接词也算进来，还能救回多少
            conn = " ".join(cell(values, "connector").lower().split())
            if conn in EXTRA_CAUSAL and cell(values, "order").startswith("conclusion_then_premise"):
                if VERB_RE.search(cell(values, "premise")):
                    near_miss[conn] = near_miss.get(conn, 0) + 1
            drop_rows.append(excel_row)
            rejected.append([
                title, excel_row, cell(values, "#"), cell(values, "record_id"),
                "no_structure_match", conn, cell(values, "order"),
                cell(values, "premise")[:300].replace("\n", " "),
                cell(values, "conclusion")[:300].replace("\n", " "),
            ])

        for excel_row in reversed(drop_rows):
            ws.delete_rows(excel_row, 1)

        kept = ws.max_row - 1
        summary[title] = (kept, len(drop_rows), hits, near_miss)
        print(f"{title}: 保留 {kept} 行，剔除 {len(drop_rows)} 行 | 命中 {hits or '{}'}")
        if near_miss:
            print(f"    补充提示：若把 {sorted(near_miss)} 也算作因果连接词，可多保留 "
                  f"{sum(near_miss.values())} 行 {near_miss}")

    if "Rejected_structure" in wb.sheetnames:
        del wb["Rejected_structure"]
    rej = wb.create_sheet("Rejected_structure")
    rej.append(["来源sheet", "原Excel行号", "#", "record_id", "剔除原因",
                "connector", "order", "premise(截断)", "conclusion(截断)"])
    for c in rej[1]:
        c.font = Font(bold=True)
    for row in rejected:
        rej.append(row)
    rej.freeze_panes = "A2"
    for letter, width in zip("ABCDEFGHI", (18, 12, 8, 26, 22, 20, 34, 70, 70)):
        rej.column_dimensions[letter].width = width

    wb.save(DST)
    keep_total = sum(v[0] for v in summary.values())
    print(f"\n共保留 {keep_total} 条 / 剔除 {len(rejected)} 条")
    print(f"输出文件: {DST}")


if __name__ == "__main__":
    main()
