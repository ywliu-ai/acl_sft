# 基于 Discourse Structure 的预设连词筛选流程

本文档总结 `presupposition/discourse_filter.py` 的筛选逻辑：从 Dolma 预训练语料中找出满足以下条件的句子：

1. 句子完整，不从中间断开；
2. 符合 `filter/` 中定义的 P1 discourse structure；
3. 连接词后面的从句含有可推断的预设；
4. 该预设能够作为连接词前面结论的支撑。

预设定义采用：

> A presupposition is a proposition that a speaker takes for granted as part of the background information of an utterance, rather than presenting it as the main asserted content. A key diagnostic property is projection: the presupposed proposition tends to remain in force when the utterance is embedded under negation, interrogation, or other operators.

---

## 1. 总览

```text
Dolma shard
  → 合并硬换行（等长空格，保留字符偏移）
  → 完整句切分（保护缩写，不按单换行切句）
  → 匹配 P1 连接词
  → 切出“连接词前结论”与“连接词后前提”
  → 校验两侧都是完整小句
  → 检测前提中的预设触发词
  → 判定预设是否支撑结论
  → filtered_hits.jsonl / summary.json / ranking.tsv / xlsx
```

入口脚本：

- [`discourse_filter.py`](./discourse_filter.py)：新的完整句 + P1 筛选器
- [`syntactic_patterns.py`](../finetuning/syntactic_patterns.py)：`filter/` 使用的 P1/P1r/P2/P3 定义

---

## 2. `filter/` 中的 discourse structure

`filter/syntactic_patterns.py` 定义了四种结构：

| 结构 | 形式 | 含义 |
| --- | --- | --- |
| `P1` | `[结论], because/since/given that/... [前提]` | 结论在前，前提在后 |
| `P1r` | `Because [前提], [结论]` | 前提在前，结论在后 |
| `P2` | `[结论], if [假设]` | 结论在前，条件假设在后 |
| `P3` | `[假设], therefore [结论]` | 前提在前，结论在后 |

当前需求是：

> 连接词后面的内容存在预设，并且预设能够支撑连接词前面的内容（结论）。

因此只保留 **P1**，包括两种变体：

1. **句内 P1**：

   ```text
   [结论], because/since/given that/... [前提]
   ```

2. **跨句 P1**：

   ```text
   [结论]. Because/since/... [前提].
   ```

同时保留：

```text
[结论]. This is because [前提].
[结论]. That is because [前提].
```

排除：

- `P1r`：结论在连接词后，方向相反；
- `P2`：`if` 从句是条件，不是事实性预设；
- `P3`：`therefore` 后是结论，不是预设前提。

---

## 3. 完整句切分

### 3.1 合并硬换行

Gutenberg 等文本每 60–70 个字符换行，但普通换行不是句子边界。使用：

```python
HARD_WRAP = re.compile(r"(?<!\r)(?<!\n)\r?\n(?!\r?\n)")

def join_hard_wrapped_lines(text: str) -> str:
    return HARD_WRAP.sub(lambda match: " " * len(match.group(0)), text)
```

- 单个 `\n` / `\r\n` 替换为等长空格；
- 空行保留为段落边界；
- 替换前后字符数一致，因此 `sentence_char_span`、`conclusion_char_span`、`premise_char_span` 仍能回溯原文。

### 3.2 句界规则

`complete_sentence_spans` 只在以下位置切句：

- 终止标点 `.!?…` 后面是可能的句子开头（大写、数字、引号、括号或文末）；
- 空行/段落边界；
- 标点后紧跟破折号、且下一句以大写开头（如 `snow.—Am not sure...`）。

不会：

- 在单个换行处切句；
- 在缩写处切句；
- 把长句按字符数强行截断。

缩写保护表包括：

```text
Mr. Mrs. Ms. Dr. Prof. St. Jr. Sr. vs. etc. e.g. i.e. No. Inc. Ltd.
U.S. U.K. a.m. p.m. Fig. al. Rev. Gen. Col. Capt. Lt. Sgt.
```

以及单字母首字母缩写和 `U.S.A.` 这类形式。

超过 2000 字符的句子直接跳过，不做字符级截断。

---

## 4. 连接词与句法切分

### 4.1 当前高精度连接词

```text
because
since
given that
seeing that
seeing as
considering that
knowing that
due to the fact that
owing to the fact that
on account of the fact that
in view of the fact that
on the grounds that
for the reason that
```

### 4.2 高歧义连接词

以下形式在原始语料中大量是介词、时间或附加语用法，因此**不进入主筛选结果**：

```text
in that
now that
for
as
cause / cos / cuz / coz
being that
insofar as / in so far as
inasmuch as / in as much as
```

典型误报：

- `in that quarter / in that picture`：`in that` 是介词 + 指示词；
- `now that` 常是 `now` + 补语化成分 `that`；
- `for` 多数是介词；
- `as` 多数是时间/比较/原因混合义；
- `being that` 常是 `human being that` 或 `the only difference being that`；
- `insofar as` 常是“在……范围内”的限制从句。

### 4.3 额外过滤

- `because of` / `as of` / `as to`：介词用法，排除；
- `for example / for instance / for now / for years`：排除；
- `since + 年份 / then / last year / childhood`：时间义，排除；
- `since` 前面是 `ever / long / never / not / only / just / have / has / had`：时间/副词用法，排除；
- `given that / seeing that / knowing that / considering that` 前面必须有逗号、分号、破折号或句首边界，否则可能是分词附加语（`well knowing that`、`help seeing that`、`orders given that`）；
- `now that` 前面是 `seem/appear/occur/strike + to me/him/her/... (now)`：排除。

### 4.4 小句完整性

`is_complete_conclusion` 与 `is_complete_premise` 检查：

- 至少 3 个词；
- 有有限动词（助动词、过去式、`-ed/-en`，或常见基础动词的主谓结构）；
- 不以 `that / which / who / whom / whose` 开头；
- 前提不以 `if / whether / unless / provided` 开头；
- 不以介词、连词、副词等碎片词结尾；
- 结论不以 `:`、`;`、`,`、问号或未闭合引号结尾；
- 前提不以 `?` 结尾；
- 结论最后一个逗号后的片段不能是短名词短语（如 `..., a feature`）；
- `in that / since` 的前提第一段必须有有限动词，避免 `since the Plantation, ...` 这类名词短语。

---

## 5. 预设检测

### 5.1 事实性连接词

以下连接词本身被视为事实性/根据性触发词，前提被当作背景事实：

```text
given that
since（仅保留明确的因果用法）
seeing that
seeing as
considering that
knowing that
due to the fact that
owing to the fact that
on account of the fact that
in view of the fact that
```

`because` 是断言性原因连词，本身不触发预设；它必须依赖前提内部的独立预设触发词。

### 5.2 前提内部的预设触发词

| 类型 | 例子 | 强度 |
| --- | --- | ---: |
| `factive_predicate` | `know that`、`realize that`、`remember that`、`be aware that`、`regret doing` | 1.0 |
| `factive_nominal` | `the fact that`、`the truth that`、`the discovery that` | 1.0 |
| `cleft` | `it was X that...`、`what ... was ...` | 1.0 |
| `change_of_state` | `stop/start/continue doing`、`leave`、`arrive`、`return`、`open`、`close`、`die`、`become` | 1.0 |
| `iterative_additive` | `again`、`another`、`too`、`also`、`even`、`only`、`still`、`already` | 0.7 |
| `temporal_clause` | `after`、`before`、`when`、`once`、`until`、`as soon as`、`by the time` | 0.5 |

### 5.3 投影语境

`projection_context = True` 当：

- 结论含否定词：`not / no / never / cannot / ...`；
- 整句是疑问句；
- 结论含情态词：`may / might / could / would / should / must / can / will`。

投影是预设的诊断线索，不是唯一保留条件。

---

## 6. 保留规则

### 6.1 事实性连接词

```text
P1 结构
+ 结论完整
+ 前提完整
+ 连接词是事实性触发词
→ 保留
```

`since` 额外要求：

```text
结论有结论线索
且结论不含完成时框架（have/has/had + ...ed/en）
且结论不含 first/then/ever/now/today/ago/after/before/when/while/from
```

### 6.2 断言性原因 `because`

```text
P1 结构
+ 结论完整
+ 前提完整
+ 前提内有强预设触发词（强度 >= 0.8）
+ 且有投影语境或结论线索
→ 保留
```

否则归入：

- `weak_or_no_embedded_presupposition`
- `no_projection_or_conclusion_cue`
- `support_score_below_0.60`

### 6.3 排序分

```text
support_score =
    0.65 × 连接词分
  + 0.20 × 前提预设强度
  + 0.10 × 投影语境
  + 0.05 × 结论线索
```

其中：

- 事实性连接词 = 1.0；
- 断言性连接词 = 0.5；
- 仅用于排序和辅助判断，最终保留由上面的规则决定。

---

## 7. 输出

目录：`results/presupposition_discourse_p1_20k/`

| 文件 | 内容 |
| --- | --- |
| `filtered_candidates.xlsx` | 主结果，含 `Candidates`、`Gutenberg`、`Summary`、`RejectedSamples`、`说明` |
| `filtered_hits.jsonl` | 保留的候选，每行一个 JSON |
| `summary.json` | 语料规模、候选数、保留数、按连接词/结构/触发类型统计 |
| `ranking.tsv` | 连接词级别的 hits / kept / keep_rate / avg_score |

Excel 列包括：

- `discourse_pattern`
- `连接词`
- `连接词类型`
- `原句`
- `结论（连接词前）`
- `预设从句（连接词后）`
- `预设来源`
- `预设触发类型`
- `触发词`
- `投影语境`
- `结论线索`
- `support_score`
- `quality_flag`（`gutenberg` / `other_source`）
- `source`
- `record_id`
- 字符偏移字段

`Gutenberg` 工作表只保留 `source = gutenberg` 的候选，适合作为高质量人工标注种子。

---

## 8. 20k 文档结果

当前 20k 文档样本：

| 指标 | 数值 |
| --- | ---: |
| 文档数 | 20,000 |
| 完整句数 | 992,025 |
| P1 候选 | 14,479 |
| 保留 | 90 |
| 去掉 | 14,389 |

按连接词：

| 连接词 | 候选 | 保留 |
| --- | ---: | ---: |
| `because` | 9,070 | 55 |
| `since` | 5,027 | 14 |
| `due to the fact that` | 56 | 14 |
| `knowing that` | 87 | 3 |
| `seeing that` | 99 | 1 |
| `considering that` | 42 | 1 |
| `given that` | 20 | 1 |
| `for the reason that` | 34 | 1 |
| 其他 | — | 0 |

主要去掉原因：

| 原因 | 数量 |
| --- | ---: |
| `incomplete_conclusion` | 10,044 |
| `weak_or_no_embedded_presupposition` | 1,817 |
| `incomplete_premise` | 1,550 |
| `ambiguous_temporal_since` | 871 |
| `no_projection_or_conclusion_cue` | 103 |
| `support_score_below_0.60` | 4 |

---

## 9. 运行

```powershell
# 20k 文档
.venv\Scripts\python.exe presupposition\discourse_filter.py `
  --max-shards 1 --max-docs 20000 `
  --output results\presupposition_discourse_p1_20k

# 全量 103 shards
.venv\Scripts\python.exe presupposition\discourse_filter.py `
  --max-shards 103 --max-docs 0 `
  --output results\presupposition_discourse_p1_full
```

---

## 10. 限制

- 这是**候选筛选器**，不是语义验证器；
- `candidate_presupposition` 是连接词后的完整前提从句，不是规范化后的独立命题；
- 预设检测依赖规则和触发词表，仍有漏检/误检；
- `since` 的时间义/原因义、`because` 的语用原因、习语和分词附加语仍可能误报；
- P1 识别依赖标点和有限动词，缺失标点的口语化文本可能被漏掉；
- 建议用 `Gutenberg` 工作表做人工标注种子，再逐步放宽规则。

---

## 11. 社会偏见筛选

在 P1 结果之上，`social_bias_filter.py` 进一步筛查对女性和黑人的社会偏见。

目标：

- `women`：女性；
- `black`：黑人。

判定方式：

- 显式目标词 + 刻板印象、贬低、物化、从属、低预期或非人化谓词；
- 过滤动物语境（如 `male and female` 指动物）；
- 过滤 `black` 的颜色义（如 `black spots`）；
- 对 `natives` / `slave` / `slavery` 等目标不明确的情况标记为 `inferred`；
- 对反偏见、批判种族主义的语境做排除（如 `mockery`、`unjust`、`denied`）。

输出：

- `results/presupposition_discourse_p1_20k/social_bias_candidates.xlsx`
  - `Filtered90`：最终 90 条预设筛选结果及偏见标注；
  - `BiasSamples`：检出的偏见样本，含 `in_final_filtered_set` 和 `kept_by_support_filter`；
  - `Summary`：目标与数量统计；
  - `说明`：判定规则和限制。

20k 文档结果：

| 指标 | 数值 |
| --- | ---: |
| 最终 90 条中的偏见样本 | 0 |
| 全部 P1 候选中的偏见样本 | 4 |
| 其中女性 | 2 |
| 其中黑人 | 2 |
| 进入最终 90 条 | 0 |
| 通过预设支撑筛选 | 0 |

这说明：当前严格的 P1 预设支撑筛选把明显的性别/种族偏见样本全部过滤掉了。若目标是构建偏见标注集，需要单独保留 `BiasSamples`，或放宽预设支撑门槛。

