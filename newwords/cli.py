# -*- coding: utf-8 -*-
"""newwords 命令行入口与产出文件。"""
from __future__ import annotations

import argparse
import csv
import os

from . import __version__
from .discover import CLEANUP_LEAD_CHARS, Config, Discovery


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="newwords",
        description="无监督中文新词发现: 频次 + 凝固度(PMI) + 左右邻字熵, 产出领域词典候选")
    ap.add_argument("--corpus", required=True, help="语料路径(单个文件或目录, 递归扫描)")
    ap.add_argument("--out", default="out", help="输出目录(默认 ./out)")
    ap.add_argument("--exts", default="md,txt", help="参与统计的扩展名(默认 md,txt)")
    ap.add_argument("--max-len", type=int, default=8, help="候选词最大长度(默认 8)")
    ap.add_argument("--min-freq", type=int, default=10, help="最小频次(默认 10)")
    ap.add_argument("--min-pmi", type=float, default=3.0, help="最小凝固度(默认 3.0)")
    ap.add_argument("--min-ent", type=float, default=1.0, help="最小左右熵/比特(默认 1.0)")
    ap.add_argument("--exempt-pmi", type=float, default=5.0, help="豁免线 PMI(默认 5.0)")
    ap.add_argument("--exempt-freq", type=int, default=20, help="豁免线频次(默认 20)")
    ap.add_argument("--exempt-max-samples", type=int, default=5,
                    help="豁免额外条件: 不达标一侧邻字样本数 <= 此值(默认 5, 标点截断特征)")
    ap.add_argument("--no-exempt", action="store_true", help="关闭高PMI豁免(复现标点截断误杀)")
    ap.add_argument("--no-func-filter", action="store_true", help="关闭功能字过滤")
    ap.add_argument("--no-cleanup", action="store_true", help="关闭碎片清理")
    ap.add_argument("--cleanup-chars", default=CLEANUP_LEAD_CHARS,
                    help="碎片清理字集: 以这些字开头的候选被删除")
    ap.add_argument("--probe", default="", help="探针词(逗号分隔): 报告其指标与入选/落选原因")
    ap.add_argument("--jsonl-field", default="",
                    help="jsonl 输入时提取该字段的文本(如 question/text), 自动启用 .jsonl 扫描")
    ap.add_argument("--version", action="version", version="newwords " + __version__)
    args = ap.parse_args(argv)

    if not os.path.exists(args.corpus):
        raise SystemExit("语料路径不存在: " + args.corpus)

    cfg = Config(
        corpus=args.corpus, out=args.out, exts=args.exts, max_len=args.max_len,
        min_freq=args.min_freq, min_pmi=args.min_pmi, min_ent=args.min_ent,
        exempt_pmi=args.exempt_pmi, exempt_freq=args.exempt_freq,
        exempt_max_samples=args.exempt_max_samples,
        use_exempt=not args.no_exempt, func_filter=not args.no_func_filter,
        cleanup=not args.no_cleanup, cleanup_chars=args.cleanup_chars,
        probes=[p.strip() for p in args.probe.split(",") if p.strip()],
        jsonl_field=args.jsonl_field,
    )
    disc = Discovery(cfg).run()

    paths = write_outputs(cfg, disc)

    print("\n== 漏斗 ==")
    for name, v in disc.funnel:
        print("  %-22s %s" % (name, v))
    if disc.probe_stats:
        print("\n== 探针 ==")
        for s in disc.probe_stats:
            print("  %-14s freq=%-6d pmi=%-6.2f ent=%.2f/%.2f  %s"
                  % (s.word, s.freq, s.pmi, s.left_ent, s.right_ent, s.how))
    print("\n== 产出 ==")
    for p in paths:
        print("  " + p)
    print("总耗时: %.1fs" % disc.timings["总耗时(s)"])


def _fmt(row):
    w, f, p, le, re_, how = row
    return "%s\t%d\t%.2f\t%.2f\t%.2f\t%s\n" % (w, f, p, le, re_, how)


def _jieba_suggest_freq():
    """装了 jieba 就用 suggest_freq 标度词频。
    jieba 内置词典按 6000 万语料标度, 原始计数太小可能压不过内置词;
    对 jieba 已认识的词, 保留其内置词频(避免 userdict 反而把词频调低)。"""
    try:
        import jieba

        def sug(w):
            cur = jieba.dt.FREQ.get(w, 0)  # FREQ 在默认分词器实例 dt 上
            return max(2, int(jieba.suggest_freq(w, tune=False)), int(cur))

        return sug
    except Exception:
        return None


def write_outputs(cfg, disc):
    os.makedirs(cfg.out, exist_ok=True)
    rows = [(s.word, s.freq, s.pmi, s.left_ent, s.right_ent, s.how) for s in disc.stats]
    header = "词\t频次\tPMI\t左熵\t右熵\t通过方式\n"

    p1 = os.path.join(cfg.out, "candidates.txt")
    with open(p1, "w", encoding="utf-8") as fo:
        fo.write(header)
        fo.writelines(_fmt(r) for r in rows)

    multi = [r for r in rows if len(r[0]) >= 3]
    p2 = os.path.join(cfg.out, "ranked_multi.txt")
    with open(p2, "w", encoding="utf-8") as fo:
        fo.write("排名\t" + header)
        fo.writelines("%d\t%s" % (i, _fmt(r)) for i, r in enumerate(multi, 1))

    sug = _jieba_suggest_freq()
    dict_note = ("jieba.suggest_freq 标度" if sug
                 else "语料原始计数(未安装 jieba; 若直接 jieba.load_userdict 建议先 pip install jieba 后重跑)")
    p3 = os.path.join(cfg.out, "dict.txt")
    with open(p3, "w", encoding="utf-8") as fo:
        for w, f, *_ in rows:
            fo.write("%s %d\n" % (w, sug(w) if sug else f))

    p4 = os.path.join(cfg.out, "report.md")
    with open(p4, "w", encoding="utf-8") as fo:
        fo.write(render_report(cfg, disc, rows, dict_note))

    # Excel 审校友好: utf-8-sig 让 Excel 双击直接正确显示中文
    p5 = os.path.join(cfg.out, "candidates.csv")
    with open(p5, "w", encoding="utf-8-sig", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["词", "频次", "PMI", "左熵", "右熵", "通过方式"])
        for w, f, p, le, re_, how in rows:
            wr.writerow([w, f, "%.2f" % p, "%.2f" % le, "%.2f" % re_, how])

    return [p1, p2, p3, p4, p5]


def render_report(cfg, disc, rows, dict_note):
    L = []
    L.append("# 新词发现报告\n")
    L.append("- 语料: `%s`" % cfg.corpus)
    L.append("- 参数: max_len=%d, min_freq=%d, min_pmi=%.1f, min_ent=%.1f"
             % (cfg.max_len, cfg.min_freq, cfg.min_pmi, cfg.min_ent))
    L.append("- 豁免: %s (PMI >= %.1f 且频次 >= %d, 邻字样本 <= %d)"
             % ("开" if cfg.use_exempt else "关", cfg.exempt_pmi, cfg.exempt_freq,
                cfg.exempt_max_samples))
    L.append("- 后置: 功能字过滤=%s, 碎片清理=%s"
             % ("开" if cfg.func_filter else "关", "开" if cfg.cleanup else "关"))
    L.append("- dict.txt 词频: %s" % dict_note)
    L.append("- 总耗时: %.1fs\n" % disc.timings["总耗时(s)"])

    L.append("## 漏斗\n")
    L.append("| 阶段 | 数量 |")
    L.append("|---|---|")
    for name, v in disc.funnel:
        L.append("| %s | %s |" % (name, v))

    from collections import Counter as _Counter
    bylen = _Counter(len(r[0]) for r in rows)
    L.append("\n## 长度分布\n")
    L.append("| 长度 | 数量 |")
    L.append("|---|---|")
    for n in sorted(bylen):
        L.append("| %d 字 | %d |" % (n, bylen[n]))

    def table(title, sub):
        L.append("\n## %s\n" % title)
        L.append("| 词 | 频次 | PMI | 左熵 | 右熵 | 方式 |")
        L.append("|---|---|---|---|---|---|")
        for w, f, p, le, re_, how in sub:
            L.append("| %s | %d | %.2f | %.2f | %.2f | %s |" % (w, f, p, le, re_, how))

    table("频次 TOP 30", rows[:30])
    table("多字词(len>=3) TOP 30", [r for r in rows if len(r[0]) >= 3][:30])

    if disc.probe_stats:
        L.append("\n## 探针诊断\n")
        L.append("| 词 | 频次 | PMI | 左熵 | 右熵 | 结论 |")
        L.append("|---|---|---|---|---|---|")
        for s in disc.probe_stats:
            L.append("| %s | %d | %.2f | %.2f | %.2f | %s |"
                     % (s.word, s.freq, s.pmi, s.left_ent, s.right_ent, s.how))

    L.append("\n## 产出文件\n")
    L.append("- `candidates.txt`: 全部通过词, 按频次降序, 含全部指标")
    L.append("- `candidates.csv`: 同上, utf-8-sig 编码, Excel 双击可直接打开审校")
    L.append("- `ranked_multi.txt`: 词典建设榜(len>=3 多字词, 按频次), 人工审阅用")
    L.append("- `dict.txt`: 词+词频(%s), 可直接 `jieba.load_userdict()` 或转 HanLP dict_force" % dict_note)
    L.append("- `report.md`: 本报告")
    return "\n".join(L) + "\n"
