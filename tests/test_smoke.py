# -*- coding: utf-8 -*-
"""冒烟测试: 合成语料验证三关过滤与豁免规则不回归。

运行: python -m unittest discover -s tests
"""
import os
import tempfile
import unittest

from newwords.cli import write_outputs
from newwords.discover import Config, Discovery

# 构造语料: "特困人员"左右语境多样(应通过); "应救尽救"只在逗号前出现(应豁免)
_prefixes = ["把", "对", "为", "关于", "给予", "向"]
_suffixes = ["的认定", "的申请", "的审核", "基本生活", "救助供养", "名单"]
CORPUS = ("".join(p + "特困人员" + s + "。" for p in _prefixes for s in _suffixes) * 5
          + "应救尽救，" * 40)


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = cls._tmp.name
        cls.corpus_path = os.path.join(d, "corpus.txt")
        with open(cls.corpus_path, "w", encoding="utf-8") as f:
            f.write(CORPUS)
        cls.out = os.path.join(d, "out")
        # exempt_pmi=3.5: "应救尽救"中"救"出现两次, 其 min-split PMI 实测约 3.94
        cfg = Config(corpus=cls.corpus_path, out=cls.out, exempt_pmi=3.5,
                     probes=["应救尽救", "救尽"])
        cls.disc = Discovery(cfg).run()
        cls.words = {s.word for s in cls.disc.stats}
        cls.cfg = cfg

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_term_found(self):
        self.assertIn("特困人员", self.words)

    def test_exemption_rescues_boundary_word(self):
        self.assertIn("应救尽救", self.words)
        probe = next(s for s in self.disc.probe_stats if s.word == "应救尽救")
        self.assertTrue(probe.passed)
        self.assertTrue(probe.how.startswith("豁免"))

    def test_fragment_rejected(self):
        # "救尽": 频次和 PMI 达标但右邻永远只有"救", 且 PMI<豁免线, 必须落选
        self.assertNotIn("救尽", self.words)

    def test_outputs_written(self):
        paths = write_outputs(self.cfg, self.disc)
        self.assertEqual(len(paths), 5)
        for p in paths:
            self.assertTrue(os.path.exists(p), p)

    def test_empty_corpus_raises(self):
        empty = os.path.join(self._tmp.name, "empty.txt")
        open(empty, "w", encoding="utf-8").close()
        with self.assertRaises(SystemExit):
            Discovery(Config(corpus=empty, out=self.out)).run()


if __name__ == "__main__":
    unittest.main()
