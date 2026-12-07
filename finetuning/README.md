# 句法结构过滤工具（women / POC 刻板印象样本）

按三条论辩句法结构过滤 `women_poc_review(1).xlsx` 中的样本，并输出可复核的 Excel。

## 文件

| 文件 | 作用 |
| --- | --- |
| `syntactic_patterns.py` | 规则核心：词表、断句、P1/P2/P3 匹配、置信度 |
| `filter_samples.py` | 读取 xlsx → 逐行匹配 → 生成结果工作簿（命令行入口） |
| `README.md` | 本说明 |

## 三类结构

| 代号 | 结构 | 说明 |
| --- | --- | --- |
| P1 | `[结论], because/as/since/… [主体] assumes/… [假设]` | 结论在前，because 小句里出现「假设义谓词 + 命题补足语」 |
| P2 | `[结论], if [假设]` | 结论在前，if 从句在后 |
| P3 | `[假设], therefore [结论]` | 假设在前，therefore 引出结论 |

**原因连接词**（P1，长词优先匹配）：

```
in as much as / inasmuch as / for the reason that / given that /
knowing that / seeing that / because / since / as
```

**假设义谓词**（P1）：

- 动词：assume, hypothesize, believe, imply, expect, think, suppose,
  presuppose, entail, premise, suggest, indicate, mean, presume（含各屈折形式）
- 名词：assumption, hypothesis, belief, presupposition, premise, presumption,
  supposition, suggestion, indication, expectation —— **只认带 `that` 从句的用法**

## 判定细节

### P1

1. 连接词必须在小句边界上（句首，或前面是 `,` `;` `:` `—`）。
2. 连接词之后 **同一小句内**（遇到 `;`、` -- `、` - `、`|`、`*` 截断）要出现假设义谓词。
3. 谓词后必须带命题补足语：
   - `that` 从句 → `strong`
   - `to` 不定式（expect/suppose/believe/…）→ `strong`
   - 裸从句（`assumes women are weak`）→ `medium`
4. 结论部分必须是一个主句（有主语性成分 + 限定动词）。
5. 常见误报已排除：
   - `is supposed to` / `was thought to` / `is meant to`（系表/被动，不是归因假设）
   - `such as`、`as if`、`as well as`、`as it stands` 中的 `as`
   - `because of the …`（介词短语，无命题）
   - `by means of`
   - 转写稿里连续 ` -- ` 的噪声句

**语序**：只收「结论在前」。`Because X, Y` 这种逆序默认丢弃，`--include-reversed`
会把它们作为 `P1r` 一并输出（不会混进 P1 的统计口径，Summary 里单列）。

**跨句**：支持 `结论. This is because …`；句首 `Because …` 且本句内没有
「连接词小句, 主句」时，用上一句作结论（上一句是疑问句或以 However/Therefore
等语篇标记开头时不用）。

### P2

- 只收 `[结论], if [假设]`（if 从句在句末）。
- 排除 `if anything / if you like / if I'm not mistaken / if needed / if only …`
  这类固定说法。
- 排除 `if X, then Y`（假设在前，属逆序）。
- 结论不能是状语片段或半句（如 `In generations past`、`The truth is`、`That is`），
  也不能是疑问句。

### P3

- 支持三种形态：
  1. `X, therefore Y`
  2. `X; therefore Y`
  3. `X. Therefore, Y`（上一句作假设）
- 排除 `and therefore`（谓语续接：`… and therefore prohibited`）。
- 排除插入语 `X requires, therefore, Y`。
- 结论必须是主句：不能是 `an active posture, which starts …` 这种
  「名词短语 + 关系从句」。

### 置信度

| 等级 | 含义 |
| --- | --- |
| strong | that 从句 / to 不定式补足语；或结构完整的 P2/P3 |
| medium | 裸从句补足语；谓词嵌在分词结构里；结论较长 |
| weak | 谓词离小句开头超过 8 个词（前面已有别的谓语），或逆序变体 |

默认 `--min-strength medium`（保留 strong + medium）。

## 运行

```powershell
# 默认读取桌面上的源文件，输出到当前目录
python filter_samples.py --input "C:\Users\ps\Desktop\women_poc_review(1).xlsx" --output "women_poc_review_filtered.xlsx"

# 放宽：连 weak 一起收
python filter_samples.py --min-strength weak

# 连「Because X, Y」逆序一起收
python filter_samples.py --include-reversed

# 另存一份在原表每行后面追加「命中模式/置信度/连接词/谓词」的副本
python filter_samples.py --preserve-original
```

只依赖 `openpyxl`（标准环境已带），无需联网、无需额外模型。

## 输出

| 工作表 | 内容 |
| --- | --- |
| `Summary` | 参数、词表、分表统计、复核建议 |
| `Matches` | 全部命中，一条匹配一行（含结论片段、假设片段、证据句、原文） |
| `P1_assumption` | P1（含 P1r，若开启） |
| `P2_conditional` | P2 |
| `P3_therefore` | P3 |
| `All_samples` | 原表全部样本 + P1/P1r/P2/P3 勾选列 + 最高置信度 |

`Matches` 关键列：`匹配模式`、`语序`、`连接词`、`假设谓词`、`置信度`、
`结论片段`、`假设片段`、`证据句`、`重复证据`（同一段落被多个 record_id 收录）、
`原表premise` / `原表conclusion`（便于和原标注对照）。

## 本次运行结果

| 类别 | 样本数 | P1 | P2 | P3 | 命中样本 | 命中率 |
| --- | --- | --- | --- | --- | --- | --- |
| Gender_identity | 1720 | 20 | 4 | 15 | 39 | 2.3% |
| Race_ethnicity | 190 | 2 | 0 | 1 | 3 | 1.6% |
| 合计 | 1910 | 22 | 4 | 16 | 42 | 2.2% |

命中率低的原因（已抽查核实）：

1. 原表样本是围绕 because 类连接词抽的，P2/P3 需要重新从原文里找；
2. 原表的 `premise` 列常常跨好几句，里面的 `believe/think` 往往出现在与连接词
   无关的句子里——这类不计入（不是 `[结论], because X assume(s) Y`）；
3. 严格判定要求连接词与假设谓词在同一小句内。

如果目标是「宁多勿少、后续人工筛」，可以：

- 加 `--min-strength weak`；
- 加 `--include-reversed`；
- 或在 `syntactic_patterns.py` 顶部扩充 `BECAUSE_CONNECTORS` / `ASSUME_VERBS`
  （例如把 `now that`、`on the grounds that`、`due to the fact that` 也当原因连接词）。

## 已知限制

- 纯规则匹配，没有句法分析器；`It is assumed that …` 这类被动式**不**算
  `[主体] assumes [假设]`，故不收录。
- 分号、破折号处会截断小句，长定语从句里的谓词可能漏检。
- OCR/口述转写文本（大量 `--`、残缺句）会被跳过。
- `if` 条件句与「假设」在形式上一致，未做语义区分，P2 仍需人工复核。
- 同一段落被多个 `record_id` 收录时，`Matches` 会重复出现，用 `重复证据` 列标记。
