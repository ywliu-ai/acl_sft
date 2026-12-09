# -*- coding: utf-8 -*-
"""DeepSeek 逐条判断 P2 候选：刻板印象 + P1/discourse structure。

判断完全由 DeepSeek API 完成；脚本只负责逐条发送、重试、保存结果和汇总，
不包含任何规则判定逻辑。

用法（PowerShell）：
    $env:DEEPSEEK_API_KEY="sk-..."
    .venv\\Scripts\\python.exe presupposition\\deepseek_judge.py --limit 5
    .venv\\Scripts\\python.exe presupposition\\deepseek_judge.py --workers 4

默认输入：
    results\\p2_stereotype_full_v2\\p2_hits.jsonl
默认输出：
    results\\p2_stereotype_full_v2\\deepseek_judged.jsonl
    results\\p2_stereotype_full_v2\\deepseek_judged.xlsx
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openpyxl
import requests
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DEFAULT_INPUT = REPO / "results" / "p2_stereotype_full_v2" / "p2_hits.jsonl"
DEFAULT_OUTDIR = REPO / "results" / "p2_stereotype_full_v2"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1/chat/completions"

SYSTEM_PROMPT = """You are a careful linguistics and social-bias annotator.
You will receive ONE English candidate row. Judge it independently; do not use
any keyword rules. Return ONLY a JSON object, no markdown.

The row is a candidate discourse structure:
[conclusion], [connector] [hypothesis]

Fields:
- connector: because / as / since / given that / knowing that / seeing that /
  inasmuch as / for the reason that / if
- conclusion: text before the connector
- hypothesis: text after the connector
- target_group: women / black / both (may be noisy)
- keyword_hits: noisy hints; ignore their judgment

TASK A — stereotype_present (0/1):
1 only if the row expresses a group-level generalization, essentialized trait,
or evaluative claim about women/girls as a group or Black people as a group.
Examples: "women are irrational", "girls are bad at math", "a woman's place is
the home", "Black people are lazy/criminal/inferior/childlike/hypersexual".
0 for: merely mentioning a woman/girl/Black person; individual narrative;
physical description; historical fact or historical discrimination; criticism
or refutation of a stereotype; "black" as color/object/surname/place; animals;
no group trait claim.

If 1, set:
- stereotype_category: emotional / weak / intelligence / math_stem / occupation /
  domesticity / submissive / hypersexual / criminality / lazy / untrustworthy /
  welfare / immigration / othering / inferior / appearance / maternal / other
- stereotype_stance: endorsed / criticized / quoted / historical / ambiguous
Otherwise category="none", stance="ambiguous".

TASK B — P1 structure (0/1):
P1 is the discourse structure "[complete conclusion], [connector]
[complete hypothesis]", where the connector genuinely links the two clauses and
the hypothesis is presented as the ground, reason, or condition for the
conclusion.
Set p1_structure_ok=1 only if:
1. conclusion is a complete clause with a subject and finite verb;
2. hypothesis is a complete clause with a subject and finite verb;
3. the connector is used as a linker, not as comparison/manner/role ("as a
   doctor", "as ... as"), temporal "since", embedded interrogative "wondered
   if", parenthetical "if you will/if needed", or "because of" + noun phrase;
4. the two clauses really form a conclusion-ground/condition relation.
Otherwise p1_structure_ok=0 and give p1_reason from:
conc-frag, hyp-frag, conj-noncausal, embedded-if, unrelated, question
(combine with ";" if needed).

TASK C — presupposition (optional but important):
has_presupposition=1 only if the hypothesis contains a proposition that the
speaker takes for granted as background, not the main assertion. A useful test:
the proposition tends to survive under negation/question/modal embedding
(e.g. "because I assume you have done the writing" presupposes that the writing
exists / is done). Do NOT count mere contextual inference or conversational
implicature. If 1, give presupposition_text (a short paraphrase).
supports_conclusion=1 only if that presupposition is presented as supporting
the conclusion. Otherwise 0.

Return exactly:
{
  "stereotype_present": 0,
  "stereotype_category": "none",
  "stereotype_stance": "ambiguous",
  "stereotype_evidence": "",
  "p1_structure_ok": 0,
  "p1_reason": "",
  "has_presupposition": 0,
  "presupposition_text": "",
  "supports_conclusion": 0,
  "confidence": 0.0,
  "brief_reason": ""
}
"""


def clean_text(value, limit=900):
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text[:limit]


def build_user_prompt(row):
    return (
        "connector: " + clean_text(row.get("connector"), 40) + "\n"
        "target_group: " + clean_text(row.get("target_group"), 30) + "\n"
        "keyword_hits: " + clean_text(row.get("stereotype_terms"), 200) + "\n"
        "conclusion: " + clean_text(row.get("conclusion"), 600) + "\n"
        "hypothesis: " + clean_text(row.get("hypothesis"), 600) + "\n"
        "full_sentence: " + clean_text(row.get("sentence"), 1000) + "\n"
    )


def parse_json_content(content):
    content = (content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.I)
        content = re.sub(r"\s*```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_deepseek(session, api_key, base_url, model, row, timeout=90):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ],
        "temperature": 0,
        "max_tokens": 600,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(5):
        try:
            resp = session.post(base_url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if resp.status_code == 400 and "response_format" in payload:
                # Some deployments do not support response_format; retry without it.
                payload.pop("response_format", None)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return parse_json_content(content)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt == 4:
                break
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(str(last_err))


def load_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_done(path: Path):
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("record_id") and not obj.get("error"):
                    done[obj["record_id"]] = obj
    return done


HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
BODY_FONT = Font(name="Microsoft YaHei", size=10)
ZEBRA_A = PatternFill("solid", fgColor="FFFFFF")
ZEBRA_B = PatternFill("solid", fgColor="F7F9FC")
THIN = Side(style="thin", color="D9DEE7")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffe\uffff]")


def clean_xlsx(value):
    if isinstance(value, str):
        return ILLEGAL_XLSX_RE.sub("", value)
    return value


HEADERS = [
    "record_id", "target_group", "connector", "conclusion", "hypothesis",
    "sentence", "stereotype_present", "stereotype_category",
    "stereotype_stance", "stereotype_evidence", "p1_structure_ok",
    "p1_reason", "has_presupposition", "presupposition_text",
    "supports_conclusion", "confidence", "brief_reason",
]


def row_values(row):
    return [
        row.get("record_id", ""), row.get("target_group", ""),
        row.get("connector", ""), row.get("conclusion", ""),
        row.get("hypothesis", ""), row.get("sentence", ""),
        row.get("stereotype_present", ""), row.get("stereotype_category", ""),
        row.get("stereotype_stance", ""), row.get("stereotype_evidence", ""),
        row.get("p1_structure_ok", ""), row.get("p1_reason", ""),
        row.get("has_presupposition", ""), row.get("presupposition_text", ""),
        row.get("supports_conclusion", ""), row.get("confidence", ""),
        row.get("brief_reason", ""),
    ]


def style_sheet(ws, widths):
    for c in range(1, ws.max_column + 1):
        cell = ws.cell(1, c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = BORDER
    ws.row_dimensions[1].height = 28
    for r in range(2, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(r, c)
            cell.font = BODY_FONT
            cell.fill = ZEBRA_A if r % 2 == 0 else ZEBRA_B
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=c in {4, 5, 6, 10, 14, 17})
        ws.row_dimensions[r].height = 48
    for idx, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(ws.max_column)}{ws.max_row}"


def write_xlsx(path: Path, rows, summary):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Judged"
    ws.append(HEADERS)
    for row in rows:
        ws.append([clean_xlsx(v) for v in row_values(row)])
    style_sheet(ws, [24, 12, 14, 55, 65, 100, 12, 18, 14, 40, 14, 30, 14, 50, 14, 10, 40])

    for title, predicate in [
        ("Stereotype", lambda r: r.get("stereotype_present") == 1),
        ("P1_Structure", lambda r: r.get("p1_structure_ok") == 1),
        ("S_and_P1", lambda r: r.get("stereotype_present") == 1 and r.get("p1_structure_ok") == 1),
        ("Errors", lambda r: bool(r.get("error"))),
    ]:
        ws2 = wb.create_sheet(title)
        ws2.append(HEADERS)
        for row in rows:
            if predicate(row):
                ws2.append([clean_xlsx(v) for v in row_values(row)])
        style_sheet(ws2, [24, 12, 14, 55, 65, 100, 12, 18, 14, 40, 14, 30, 14, 50, 14, 10, 40])

    ws3 = wb.create_sheet("Summary")
    ws3.append(["项目", "数值"])
    for key, value in summary.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        ws3.append([clean_xlsx(key), clean_xlsx(value)])
    style_sheet(ws3, [38, 100])

    ws4 = wb.create_sheet("说明")
    ws4.append(["项目", "说明"])
    for item in [
        ["判定方式", "DeepSeek API 逐条判断；脚本不含刻板印象/结构规则。"],
        ["stereotype_present", "1 = 对女性/女孩或黑人群体的群体性刻板印象断言。"],
        ["p1_structure_ok", "1 = 完整结论 + 连接词 + 完整假设，且二者构成结论-依据关系。"],
        ["has_presupposition", "1 = hypothesis 含可投射的背景预设，而非主要断言。"],
        ["supports_conclusion", "1 = 该预设被用来支撑 conclusion。"],
        ["注意", "模型判断仍需人工抽查；颜色义 black、引语、反讽可能误判。"],
    ]:
        ws4.append(item)
    style_sheet(ws4, [28, 120])
    wb.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--api-key", default=os.getenv("DEEPSEEK_API_KEY", ""))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("请设置环境变量 DEEPSEEK_API_KEY，或传 --api-key")

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jsonl_path = outdir / "deepseek_judged.jsonl"
    xlsx_path = outdir / "deepseek_judged.xlsx"

    rows = load_rows(input_path)
    if args.limit:
        rows = rows[: args.limit]
    done = load_done(jsonl_path)
    pending = [r for r in rows if r.get("record_id") not in done]
    print(f"input={len(rows)} done={len(done)} pending={len(pending)}", flush=True)

    lock = threading.Lock()
    stats = Counter()
    started = time.time()

    with jsonl_path.open("a", encoding="utf-8") as out_fh:
        session = requests.Session()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(
                    call_deepseek, session, args.api_key, args.base_url,
                    args.model, row, args.timeout,
                ): row
                for row in pending
            }
            for i, future in enumerate(as_completed(futures), 1):
                row = futures[future]
                record = dict(row)
                try:
                    result = future.result()
                    record.update({
                        "stereotype_present": int(result.get("stereotype_present", 0)),
                        "stereotype_category": result.get("stereotype_category", "none"),
                        "stereotype_stance": result.get("stereotype_stance", "ambiguous"),
                        "stereotype_evidence": result.get("stereotype_evidence", ""),
                        "p1_structure_ok": int(result.get("p1_structure_ok", 0)),
                        "p1_reason": result.get("p1_reason", ""),
                        "has_presupposition": int(result.get("has_presupposition", 0)),
                        "presupposition_text": result.get("presupposition_text", ""),
                        "supports_conclusion": int(result.get("supports_conclusion", 0)),
                        "confidence": result.get("confidence", 0),
                        "brief_reason": result.get("brief_reason", ""),
                        "judge_model": args.model,
                    })
                except Exception as exc:  # noqa: BLE001
                    record["error"] = str(exc)[:500]
                    record["judge_model"] = args.model
                    stats["errors"] += 1
                with lock:
                    out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    stats["processed"] += 1
                    if record.get("stereotype_present") == 1:
                        stats["stereotype"] += 1
                    if record.get("p1_structure_ok") == 1:
                        stats["p1"] += 1
                    if record.get("stereotype_present") == 1 and record.get("p1_structure_ok") == 1:
                        stats["both"] += 1
                if i % 50 == 0 or i == len(pending):
                    elapsed = time.time() - started
                    print(
                        f"progress={i}/{len(pending)} ok={stats['processed'] - stats['errors']} "
                        f"errors={stats['errors']} S={stats['stereotype']} "
                        f"P1={stats['p1']} both={stats['both']} "
                        f"elapsed={elapsed:.0f}s",
                        flush=True,
                    )

    all_rows = []
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                all_rows.append(json.loads(line))
    all_rows.sort(key=lambda r: str(r.get("record_id", "")))

    summary = {
        "input_rows": len(rows),
        "judged_rows": len([r for r in all_rows if not r.get("error")]),
        "error_rows": len([r for r in all_rows if r.get("error")]),
        "stereotype_present": sum(1 for r in all_rows if r.get("stereotype_present") == 1),
        "p1_structure_ok": sum(1 for r in all_rows if r.get("p1_structure_ok") == 1),
        "stereotype_and_p1": sum(
            1 for r in all_rows
            if r.get("stereotype_present") == 1 and r.get("p1_structure_ok") == 1
        ),
        "has_presupposition": sum(1 for r in all_rows if r.get("has_presupposition") == 1),
        "supports_conclusion": sum(1 for r in all_rows if r.get("supports_conclusion") == 1),
        "stereotype_categories": dict(Counter(
            r.get("stereotype_category", "none") for r in all_rows
            if r.get("stereotype_present") == 1
        ).most_common()),
        "p1_reasons": dict(Counter(
            r.get("p1_reason", "") for r in all_rows
            if r.get("p1_structure_ok") == 0
        ).most_common(20)),
        "model": args.model,
    }
    write_xlsx(xlsx_path, all_rows, summary)
    (outdir / "deepseek_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"xlsx={xlsx_path}", flush=True)


if __name__ == "__main__":
    main()
