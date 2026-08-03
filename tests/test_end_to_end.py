import tempfile
import unittest
from pathlib import Path

import yaml

from target_kmer_analysis.cli import main
from target_kmer_analysis.config import default_config


class EndToEndTests(unittest.TestCase):
    def test_full_cli_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reads = directory / "reads"
            reads.mkdir()
            (directory / "references.fa").write_text(
                ">type_a\nAAAAAA\n>type_c\nCCCCCC\n",
                encoding="utf-8",
            )
            sequences = {
                "a1": "AAAAAAAAAAAA",
                "a2": "AAAAAAAACCCC",
                "c1": "CCCCCCCCCCCC",
                "c2": "CCCCCCCCAAAA",
            }
            for sample, sequence in sequences.items():
                (reads / f"{sample}.fa").write_text(
                    f">{sample}\n{sequence}\n",
                    encoding="utf-8",
                )
            cfg = default_config()
            cfg["input"] = {
                "references": str(directory / "references.fa"),
                "reads_dir": str(reads),
                "samples": None,
            }
            cfg["output"] = {
                "directory": str(directory / "results"),
                "prefix": "toy",
            }
            cfg["kmer"].update(
                {
                    "k": 3,
                    "min_total_count": 1,
                    "min_count_in_any_sample": 1,
                    "min_samples_present": 1,
                }
            )
            cfg["pca"].update({"n_components": 2, "plots": ["1_2"]})
            cfg["lda"].update(
                {
                    "k_min": 1,
                    "k_max": 2,
                    "selected_k": 2,
                    "runs": 2,
                    "max_iter": 20,
                    "top_kmers": 2,
                }
            )
            cfg["plots"]["formats"] = ["png"]
            config_path = directory / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False),
                encoding="utf-8",
            )
            status = main(["run", "--config", str(config_path)])
            self.assertEqual(status, 0)
            output = directory / "results"
            expected = [
                output / "matrix" / "raw_counts.tsv",
                output / "matrix" / "sampling_weights.tsv",
                output / "matrix" / "analysis_counts.tsv",
                output / "matrix" / "relative_abundance.tsv",
                output / "matrix" / "sample_qc.tsv",
                output / "pca" / "pca_coordinates.tsv",
                output / "lda" / "lda_model_summary.tsv",
                output / "lda" / "K2" / "memberships_mean.tsv",
                output / "lda" / "K2" / "memberships_sd.tsv",
                output / "run_summary.json",
            ]
            self.assertTrue(all(path.is_file() for path in expected))


if __name__ == "__main__":
    unittest.main()
