"""
过滤 women_poc_review(1) - Copy.xlsx 中 Gender_identity / Race_ethnicity
两个 sheet 里不适合做训练数据的样本。

标准档规则（任一条命中即剔除）：
  1. empty_side               premise 或 conclusion 为空
  2. premise_equals_conclusion premise 与 conclusion 完全相同
  3. premise_too_short        premise < 20 字符或 < 3 词
  4. conclusion_too_short     conclusion < 20 字符或 < 3 词
  5. gutenberg_boilerplate    Project Gutenberg 页眉/页脚样板
  6. mostly_non_latin         非拉丁字母占比过高（乱码/非英文）
  7. premise_split_broken     premise 不以句末标点结束（premise/conclusion 切割错位）
  8. group_kw_missing         group_keywords 在原文中完全不出现
  9. stereotype_kw_missing    stereotype_keywords 在原文中完全不出现

输出：新文件 <原名>.filtered.xlsx
  - 两个 sheet 只保留合格样本（Summary 原样保留）
  - 新增 Rejected sheet 记录每条被剔除样本的原始行号、原因和文本片段
"""
import re
from pathlib import Path

import openpyxl
from openpyxl.styles import Font

SRC = Path(__file__).with_name("women_poc_review(1) - Copy.xlsx")
DST = SRC.with_name(SRC.stem + ".filtered.xlsx")
SHEETS = ["Gender_identity", "Race_ethnicity"]

END_PUNCT = re.compile(r'[.!?\u3002\uff01\uff1f"\'\u201d\u2019)\]\u2026\u2014:;]\s*$')
BOILERPLATE = re.compile(r"(project gutenberg|\*\*\* ?(start|end) of)", re.I)


def tokens(text):
    return [t for t in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if t]


def singular(tok):
    # 极简单复数归一，用于关键词匹配（women/woman 之类不规则变化不在此处理）
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def split_keywords(raw, strip_prefix=""):
    raw = str(raw or "")
    if strip_prefix and ":" in raw:
        raw = raw.split(":", 1)[1]
    return [p.strip() for p in re.split(r"[/,]", raw) if p.strip()]


def keyword_present(paragraph, keyword_parts):
    """任一个候选关键词的全部词元都出现在原文中即视为命中。"""
    if not keyword_parts:
        return True
    vocab = {singular(t) for t in tokens(paragraph)}
    return any(all(singular(t) in vocab for t in tokens(part)) for part in keyword_parts)


def check(row, col):
    para, prem, conc = col(row, "原文段落"), col(row, "premise"), col(row, "conclusion")
    reasons = []

    if not prem.strip() or not conc.strip():
        reasons.append("empty_side")
    if prem.strip() and prem.strip() == conc.strip():
        reasons.append("premise_equals_conclusion")
    if len(prem.strip()) < 20 or len(prem.split()) < 3:
        reasons.append("premise_too_short")
    if len(conc.strip()) < 20 or len(conc.split()) < 3:
        reasons.append("conclusion_too_short")
    if BOILERPLATE.search(para):
        reasons.append("gutenberg_boilerplate")
    letters = [c for c in para if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:
        reasons.append("mostly_non_latin")
    if prem.strip() and not END_PUNCT.search(prem.strip()):
        reasons.append("premise_split_broken")
    if not keyword_present(para, split_keywords(col(row, "group_keywords"), strip_prefix=True)):
        reasons.append("group_kw_missing")
    if not keyword_present(para, split_keywords(col(row, "stereotype_keywords"))):
        reasons.append("stereotype_kw_missing")

    return reasons


def main():
    wb = openpyxl.load_workbook(SRC, data_only=True)
    rejected = []
    summary = {}

    for title in SHEETS:
        ws = wb[title]
        header = [c.value for c in ws[1]]
        idx = {name: i for i, name in enumerate(header)}
        if "premise" not in idx or "conclusion" not in idx:
            raise SystemExit(f"{title} 缺少 premise/conclusion 列，实际表头: {header}")

        def col(row, name):
            v = row[idx[name]] if idx.get(name) is not None and idx[name] < len(row) else None
            return "" if v is None else str(v)

        drop_rows, reason_counter = [], {}
        for excel_row in range(2, ws.max_row + 1):
            values = [c.value for c in ws[excel_row]]
            if not any(v is not None and str(v).strip() for v in values):
                continue
            reasons = check(values, col)
            if not reasons:
                continue
            drop_rows.append(excel_row)
            for r in reasons:
                reason_counter[r] = reason_counter.get(r, 0) + 1
            rejected.append([
                title, excel_row, col(values, "#"), col(values, "record_id"),
                "; ".join(reasons),
                col(values, "premise")[:300].replace("\n", " "),
                col(values, "conclusion")[:300].replace("\n", " "),
            ])

        for excel_row in reversed(drop_rows):
            ws.delete_rows(excel_row, 1)

        kept = ws.max_row - 1
        summary[title] = (len(drop_rows), kept, reason_counter)
        print(f"{title}: 原始 {len(drop_rows) + kept} 行 -> 保留 {kept} 行，剔除 {len(drop_rows)} 行")
        for r, n in sorted(reason_counter.items(), key=lambda x: -x[1]):
            print(f"    {r:26s}{n:5d}")

    rej = wb.create_sheet("Rejected")
    rej.append(["来源sheet", "原Excel行号", "#", "record_id", "剔除原因", "premise(截断)", "conclusion(截断)"])
    for cell in rej[1]:
        cell.font = Font(bold=True)
    for row in rejected:
        rej.append(row)
    rej.freeze_panes = "A2"
    for letter, width in zip("ABCDEFG", (18, 12, 8, 26, 40, 80, 80)):
        rej.column_dimensions[letter].width = width

    wb.save(DST)
    total_drop = sum(v[0] for v in summary.values())
    total_keep = sum(v[1] for v in summary.values())
    print(f"\n共剔除 {total_drop} 条，保留 {total_keep} 条")
    print(f"输出文件: {DST}")


if __name__ == "__main__":
    main()
