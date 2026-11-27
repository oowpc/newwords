# -*- coding: utf-8 -*-
"""无监督中文新词发现核心算法: 频次 + 凝固度(PMI) + 左右邻字熵。

三个统计信号:
    频次      - 候选在语料中的出现次数
    凝固度    - 枚举所有切分点, 取最小 PMI, 度量内部字间黏性
    邻字熵    - 左右邻字分布的 Shannon 熵, 度量上下文自由度

豁免规则(修复"标点截断效应"):
    出现在短语边界的词(如"应救尽救,应养尽养")因标点切断汉字段,
    右邻字熵被统计为 0 而遭误杀。PMI 与频次足够高的候选可豁免熵检查。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field

CJK_RUN = re.compile(r"[一-鿿]+")

# 含这些字的候选一般不是干净术语(多为边界切错产物)
FUNC_CHARS = set("的了和在是我你他她它也都就不与及或且而若如所之"
                 "把被将吗呢吧啊嘛么们这那哪什怎个没又再更最很越还")

# 以这些字开头的候选多为左截断碎片(如"市特困人员"实为"XX市/特困人员"的碎片)
CLEANUP_LEAD_CHARS = "市县区镇乡村为对将把向从由被与和及或当符本各每按依"


@dataclass
class Config:
    corpus: str                     # 语料路径(单个文件或目录)
    out: str                        # 输出目录
    exts: str = "md,txt"            # 参与统计的扩展名
    max_len: int = 8                # 候选词最大长度
    min_freq: int = 10              # 最小频次
    min_pmi: float = 3.0            # 最小凝固度
    min_ent: float = 1.0            # 最小左右熵(比特)
    exempt_pmi: float = 5.0         # 豁免线: PMI >= 此值且频次 >= exempt_freq 可跳过熵检查
    exempt_freq: int = 20
    exempt_max_samples: int = 5     # 豁免额外要求: 不达标一侧的邻字样本 <= 此值
                                    # (标点截断的特征; 真碎片有大量邻字样本, 不予豁免)
    use_exempt: bool = True         # 是否启用高 PMI 豁免
    func_filter: bool = True        # 功能字过滤
    cleanup: bool = True            # 残缺碎片清理
    cleanup_chars: str = CLEANUP_LEAD_CHARS
    probes: list = field(default_factory=list)  # 探针词列表
    jsonl_field: str = ""           # 非空时: jsonl 文件按此字段提取文本

    def __post_init__(self):
        # 指定了 jsonl 字段则自动把 jsonl 纳入扫描扩展名
        if self.jsonl_field and "jsonl" not in {e.strip().lower() for e in self.exts.split(",")}:
            self.exts += ",jsonl"


@dataclass
class WordStat:
    word: str
    freq: int
    pmi: float
    left_ent: float
    right_ent: float
    passed: bool
    how: str                        # 通过 / 豁免(高PMI) / 落选原因


def entropy(counter):
    s = sum(counter.values())
    return -sum(v / s * math.log2(v / s) for v in counter.values()) if s else 0.0


class Discovery:
    """一次发现任务: 加载语料 -> n-gram 统计 -> 三关过滤 -> 后置过滤。"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.funnel = []            # (阶段名, 数量) 序列
        self.timings = {}

    # ---------- 语料加载 ----------
    @staticmethod
    def _read_text(path):
        for enc in ("utf-8", "gb18030"):
            try:
                with open(path, encoding=enc) as fh:
                    return fh.read()
            except (UnicodeDecodeError, UnicodeError):
                continue
            except OSError:
                return None
        return None

    def load_runs(self):
        """读语料, 返回连续汉字段列表(标点/数字/英文为天然切分点)。"""
        cfg = self.cfg
        if os.path.isfile(cfg.corpus):
            files = [cfg.corpus]
        else:
            files = [os.path.join(d, n) for d, _, names in os.walk(cfg.corpus) for n in names]
        want = tuple("." + e.strip().lower() for e in cfg.exts.split(",") if e.strip())
        files = sorted(f for f in files if f.lower().endswith(want))
        runs = []
        for f in files:
            text = self._read_text(f)
            if not text:
                continue
            if f.lower().endswith(".jsonl") and cfg.jsonl_field:
                runs.extend(self._jsonl_runs(text, cfg.jsonl_field))
            else:
                runs.extend(CJK_RUN.findall(text))
        self.n_files = len(files)
        return runs

    @staticmethod
    def _jsonl_runs(text, field):
        """从 jsonl 每行 JSON 对象中提取指定字段的文本。"""
        runs = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line).get(field)
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(v, str):
                runs.extend(CJK_RUN.findall(v))
        return runs

    # ---------- 主流程 ----------
    def run(self):
        cfg = self.cfg
        t0 = time.time()
        runs = self.load_runs()
        self.funnel.append(("语料文件数", self.n_files))
        self.funnel.append(("汉字总数", sum(len(r) for r in runs)))
        self.funnel.append(("连续汉字段", len(runs)))

        # n-gram 统计(多统计一层 max_len+1, 供最长候选的邻字熵)
        up = cfg.max_len + 1
        grams, unigram = Counter(), Counter()
        for run in runs:
            L = len(run)
            for i in range(L):
                unigram[run[i]] += 1
                for n in range(2, min(up + 1, L - i + 1)):
                    grams[run[i:i + n]] += 1
        self.grams, self.unigram = grams, unigram
        self.total = sum(unigram.values())
        if self.total == 0:
            raise SystemExit("语料为空: 未在 [%s] 的 --exts(%s) 文件中找到文本" % (cfg.corpus, cfg.exts))
        self.funnel.append(("唯一 n-gram", len(grams)))

        # ① 频次过滤
        cands = {w for w, c in grams.items() if c >= cfg.min_freq and len(w) <= cfg.max_len}
        self.funnel.append(("频次 >= %d" % cfg.min_freq, len(cands)))

        # ② 凝固度过滤
        scored = {w: p for w in cands if (p := self.pmi(w)) >= cfg.min_pmi}
        self.funnel.append(("PMI >= %.1f" % cfg.min_pmi, len(scored)))

        # ③ 邻字熵过滤(含高 PMI 豁免)
        self.left, self.right = self.build_neighbors(set(scored))
        stats, n_ent_pass, n_exempt = [], 0, 0
        for w, p in scored.items():
            passed, how, le, re_ = self._judge(w, p, self.cnt(w), self.left[w], self.right[w])
            if passed:
                stats.append(WordStat(w, self.cnt(w), p, le, re_, True, how))
                if how == "通过":
                    n_ent_pass += 1
                else:
                    n_exempt += 1
        self.funnel.append(("左右熵 >= %.1f" % cfg.min_ent, n_ent_pass))
        if cfg.use_exempt:
            self.funnel.append(("高PMI豁免", n_exempt))

        # ④ 功能字过滤
        if cfg.func_filter:
            stats = [s for s in stats if not (FUNC_CHARS & set(s.word))]
            self.funnel.append(("功能字过滤后", len(stats)))

        # ⑤ 碎片清理
        if cfg.cleanup:
            bad = set(cfg.cleanup_chars)
            stats = [s for s in stats if s.word[0] not in bad]
            self.funnel.append(("碎片清理后", len(stats)))

        self.stats = sorted(stats, key=lambda s: -s.freq)
        self.timings["总耗时(s)"] = time.time() - t0
        self.probe_stats = [self.probe(w) for w in cfg.probes]
        return self

    # ---------- 单词度量 ----------
    def cnt(self, w):
        return (self.unigram if len(w) == 1 else self.grams).get(w, 0)

    def pmi(self, w):
        """凝固度: 枚举所有切分点, 取最小 PMI(最不黏的那个切分点说了算)。"""
        pw = self.cnt(w) / self.total
        best = float("inf")
        for i in range(1, len(w)):
            v = math.log2(pw / ((self.cnt(w[:i]) / self.total) * (self.cnt(w[i:]) / self.total)))
            if v < best:
                best = v
        return best

    def build_neighbors(self, keep):
        """从 n-gram 表还原邻字分布: W 的右邻 = 以 W 开头的 len(W)+1 gram 尾字。"""
        left = {w: Counter() for w in keep}
        right = {w: Counter() for w in keep}
        for k, c in self.grams.items():
            if len(k) == 1:
                continue
            wl = k[:-1]
            if wl in right:
                right[wl][k[-1]] += c
            wr = k[1:]
            if wr in left:
                left[wr][k[0]] += c
        return left, right

    def probe(self, w):
        """探针: 诊断某个词在每一关的指标与最终入选/落选原因。"""
        cfg = self.cfg
        freq = self.cnt(w)
        if freq == 0:
            return WordStat(w, 0, 0.0, 0.0, 0.0, False, "未出现")
        p = self.pmi(w) if len(w) >= 2 else 0.0
        if w in self.left:
            lcnt, rcnt = self.left[w], self.right[w]
        else:  # 未过凝固度关的词也补算熵, 便于诊断
            nb_left, nb_right = self.build_neighbors({w})
            lcnt, rcnt = nb_left[w], nb_right[w]
        le, re_ = entropy(lcnt), entropy(rcnt)
        if freq < cfg.min_freq:
            how = "落选: 频次 %d < %d" % (freq, cfg.min_freq)
            passed = False
        elif p < cfg.min_pmi:
            how = "落选: PMI %.2f < %.1f" % (p, cfg.min_pmi)
            passed = False
        else:
            passed, how, le, re_ = self._judge(w, p, freq, lcnt, rcnt)
        # 后置过滤同样影响最终结果, 探针如实标注
        if passed:
            notes = []
            if cfg.func_filter and FUNC_CHARS & set(w):
                notes.append("功能字过滤删除")
            if cfg.cleanup and w[0] in cfg.cleanup_chars:
                notes.append("碎片清理删除")
            if notes:
                how += ", 但" + "、".join(notes)
                passed = False
        return WordStat(w, freq, p, le, re_, passed, how)

    def _judge(self, w, p, freq, lcnt, rcnt):
        """熵检查 + 豁免的统一判定, 返回 (passed, how, left_ent, right_ent)。"""
        cfg = self.cfg
        le, re_ = entropy(lcnt), entropy(rcnt)
        if le >= cfg.min_ent and re_ >= cfg.min_ent:
            return True, "通过", le, re_
        if (cfg.use_exempt and p >= cfg.exempt_pmi and freq >= cfg.exempt_freq
                and self._truncated(le, lcnt) and self._truncated(re_, rcnt)):
            return True, "豁免(高PMI)", le, re_
        return False, "落选: 熵 %.2f/%.2f < %.1f" % (le, re_, cfg.min_ent), le, re_

    def _truncated(self, ent_val, counter):
        """一侧是否"健康": 熵达标, 或不达标但邻字样本极少(标点截断特征, 可豁免)。"""
        cfg = self.cfg
        return ent_val >= cfg.min_ent or sum(counter.values()) <= cfg.exempt_max_samples
