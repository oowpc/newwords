# newwords — 无监督中文新词发现

从纯文本语料中自动挖掘领域术语（新词发现），产出可直接挂到 jieba / HanLP 的词典。
不依赖任何模型和第三方库，纯标准库实现。

## 原理

三个统计信号组成"漏斗"：

| 信号 | 度量 | 作用 |
|---|---|---|
| 频次 | 候选 n-gram 出现次数 | 砍掉一次性噪声 |
| 凝固度 (PMI) | 枚举切分点取最小互信息 | 砍掉"碰巧相邻"（如`人员认定`） |
| 左右邻字熵 | 邻字分布的 Shannon 熵 | 砍掉"碎片"（如`应救尽`右边永远是`救`） |

**高 PMI 豁免**：出现在短语边界的词（如"应救尽救，应养尽养"）因标点切断汉字段，
右邻熵统计为 0 会被熵检查误杀。PMI ≥ `--exempt-pmi` 且频次 ≥ `--exempt-freq` 的候选可豁免。
为避免把真碎片（如`础设施`）一并救回，豁免还要求**不达标一侧的邻字样本 ≤ `--exempt-max-samples`（默认 5）**——
标点截断的特征是邻字样本几乎为零，而真碎片有大量邻字样本。

**后置过滤**：功能字过滤（含`的/了/和`等字的多为切错边界）、碎片清理
（以`市/县/区/为…`开头的多为左截断碎片，如`市特困人员`）。

## 安装

```bash
pip install -e .
# 或: uv pip install -e .
```

## 用法

```bash
# 基本用法: 对目录递归扫描 md/txt
newwords --corpus path\to\corpus --out out_dir

# 调阈值 + 探针诊断
newwords --corpus corpus --out out \
  --min-freq 20 --min-pmi 3.5 --min-ent 0.8 --max-len 8 \
  --probe 应救尽救,应养尽养,分级负责

# jsonl 输入(如 KE 管线数据): 指定提取字段
newwords --corpus qa_data --jsonl-field question --out out

# 复现无豁免行为(看误杀)/关闭后置过滤
newwords --corpus corpus --no-exempt --no-func-filter --no-cleanup
```

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--corpus` | (必填) | 语料路径，文件或目录（目录递归扫描） |
| `--out` | `./out` | 输出目录 |
| `--exts` | `md,txt` | 参与统计的扩展名 |
| `--max-len` | 8 | 候选词最大长度 |
| `--min-freq` | 10 | 最小频次 |
| `--min-pmi` | 3.0 | 最小凝固度 |
| `--min-ent` | 1.0 | 最小左右熵（比特） |
| `--exempt-pmi` / `--exempt-freq` | 5.0 / 20 | 豁免线 |
| `--exempt-max-samples` | 5 | 豁免额外条件：不达标一侧邻字样本数上限 |
| `--no-exempt` | 关 | 关闭豁免 |
| `--no-func-filter` | 关 | 关闭功能字过滤 |
| `--no-cleanup` | 关 | 关闭碎片清理 |
| `--cleanup-chars` | 见代码 | 碎片清理字集 |
| `--probe` | 无 | 探针词，逗号分隔，诊断入选/落选原因 |
| `--jsonl-field` | 无 | jsonl 文件按此字段提取文本，自动启用 `.jsonl` 扫描 |

## 产出文件

| 文件 | 内容 |
|---|---|
| `candidates.txt` | 全部通过词，按频次降序，含频次/PMI/左右熵/通过方式 |
| `candidates.csv` | 同上，utf-8-sig 编码，Excel 双击直接打开（审校友好） |
| `ranked_multi.txt` | 词典建设榜（len≥3 多字词），人工审阅用 |
| `dict.txt` | `词 词频`：装了 jieba 时自动用 `suggest_freq` 标度（原始计数太小会压不过 jieba 内置词），直接 `jieba.load_userdict()` 可用 |
| `report.md` | 本次运行的配置、漏斗、分布、TOP 榜、探针诊断 |

## 测试

```bash
python -m unittest discover -s tests
```

合成语料冒烟测试覆盖：术语入选、标点截断词豁免、碎片拒绝、产出文件、空语料报错。

## 已知局限

- 统计信号度量的是"词性"不是"领域性"：通用语料需结合领域对比（如 TF-IDF 式频次比）。
- 阈值是经验值，换语料建议先用默认跑、看 report.md 漏斗再调。
- 碎片清理是有损启发式（可能误删以`乡`开头的真词如`乡村振兴`），可用 `--cleanup-chars` 收紧。
- 纯 Python 单线程：百万字级语料秒级完成；亿字级建议先抽样或换 PySpark。
