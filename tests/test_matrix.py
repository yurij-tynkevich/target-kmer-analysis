import tempfile
import unittest
from pathlib import Path

import pandas as pd

from target_kmer_analysis.config import default_config
from target_kmer_analysis.errors import TargetKmerError
from target_kmer_analysis.matrix import build_matrix, filter_raw_counts


class MatrixTests(unittest.TestCase):
    def _base_config(self, directory: Path) -> dict:
        cfg = default_config()
        cfg["input"]["references"] = str(directory / "reference.fa")
        cfg["input"]["reads_dir"] = str(directory / "reads")
        cfg["input"]["samples"] = None
        cfg["output"]["directory"] = str(directory / "results")
        cfg["kmer"].update(
            {
                "k": 3,
                "min_total_count": 1,
                "min_count_in_any_sample": 1,
                "min_samples_present": 1,
            }
        )
        cfg["compute"]["threads"] = 1
        return cfg

    def test_quality_filtering_and_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reads = directory / "reads"
            reads.mkdir()
            (directory / "reference.fa").write_text(">r\nAAAAAA\n", encoding="utf-8")
            (reads / "sample.fastq").write_text(
                "@good\nAAAAA\n+\nIIIII\n@low\nAAAAA\n+\nII!II\n",
                encoding="utf-8",
            )
            cfg = self._base_config(directory)
            cfg["quality"].update({"enabled": True, "min_base_quality": 20})
            result = build_matrix(cfg)
            qc = result.qc.loc["sample"]
            self.assertEqual(int(qc["total_windows"]), 6)
            self.assertEqual(int(qc["valid_acgt_windows"]), 6)
            self.assertEqual(int(qc["low_quality_windows"]), 3)
            self.assertEqual(int(qc["eligible_windows"]), 3)
            self.assertEqual(int(qc["target_matched_occurrences"]), 3)
            self.assertAlmostEqual(float(qc["matching_fraction"]), 1.0)
            self.assertEqual(int(result.raw_counts.loc["sample", "AAA"]), 3)

    def test_quality_true_rejects_fasta_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reads = directory / "reads"
            reads.mkdir()
            (directory / "reference.fa").write_text(">r\nAAAAAA\n", encoding="utf-8")
            (reads / "sample.fa").write_text(">s\nAAAAA\n", encoding="utf-8")
            cfg = self._base_config(directory)
            cfg["quality"]["enabled"] = True
            with self.assertRaises(TargetKmerError):
                build_matrix(cfg)

    def test_sampling_weight_is_separate_from_raw_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reads = directory / "reads"
            reads.mkdir()
            (directory / "reference.fa").write_text(
                ">r\nAAAAAA\n",
                encoding="utf-8",
            )
            (reads / "sample.fa").write_text(
                ">sample\nAAAAA\n",
                encoding="utf-8",
            )
            cfg = self._base_config(directory)
            cfg["kmer"]["sampling"] = "bidirectional_end_anchored"
            result = build_matrix(cfg)
            self.assertEqual(int(result.sampling_weights.loc["AAA"]), 2)
            self.assertEqual(int(result.raw_counts.loc["sample", "AAA"]), 3)
            self.assertEqual(int(result.analysis_counts.loc["sample", "AAA"]), 6)
            self.assertEqual(
                int(result.qc.loc["sample", "raw_retained_count_sum"]),
                3,
            )
            self.assertEqual(
                int(result.qc.loc["sample", "normalization_denominator"]),
                6,
            )

    def test_raw_filter_precedes_normalization(self):
        raw = pd.DataFrame(
            {"AAA": [8, 3], "CCC": [100, 0], "GGG": [1, 1]},
            index=["s1", "s2"],
        )
        cfg = {
            "min_total_count": 10,
            "min_count_in_any_sample": 2,
            "min_samples_present": 1,
            "filter_logic": "all",
        }
        filtered, report = filter_raw_counts(raw, cfg)
        self.assertEqual(filtered.columns.tolist(), ["AAA", "CCC"])
        self.assertFalse(bool(report.loc["GGG", "retained"]))


if __name__ == "__main__":
    unittest.main()
