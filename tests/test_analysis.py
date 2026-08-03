import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from target_kmer_analysis.config import default_config
from target_kmer_analysis.lda import run_consensus_lda
from target_kmer_analysis.pca import run_pca


class AnalysisTests(unittest.TestCase):
    def test_pca_uses_hellinger_values(self):
        relative = pd.DataFrame(
            [[1.0, 0.0], [0.25, 0.75], [0.0, 1.0]],
            index=["a", "b", "c"],
            columns=["AAA", "CCC"],
        )
        cfg = default_config()["pca"]
        cfg["n_components"] = 2
        result = run_pca(relative, cfg)
        np.testing.assert_allclose(
            result.hellinger.loc["b"].to_numpy(),
            np.sqrt([0.25, 0.75]),
        )
        self.assertEqual(result.coordinates.shape, (3, 2))

    def test_consensus_lda_outputs_mean_and_sd(self):
        raw = pd.DataFrame(
            [
                [80, 20, 0, 0],
                [70, 30, 0, 0],
                [0, 0, 75, 25],
                [0, 0, 65, 35],
            ],
            index=["a1", "a2", "b1", "b2"],
            columns=["AAA", "AAC", "CCC", "CCA"],
        )
        reference_summary = pd.DataFrame(
            {
                "occurrences_in_references": [1, 1, 1, 1],
                "number_of_references": [1, 1, 1, 1],
                "references": ["a", "a", "b", "b"],
                "minimum_edge_distance": [0, 1, 0, 1],
                "any_edge_occurrence": [True, True, True, True],
                "all_occurrences_edge_associated": [True, True, True, True],
            },
            index=raw.columns,
        )
        cfg = default_config()["lda"]
        cfg.update(
            {
                "k_min": 1,
                "k_max": 2,
                "selected_k": 2,
                "runs": 3,
                "max_iter": 30,
                "top_kmers": 2,
            }
        )
        result = run_consensus_lda(raw, cfg, 1, reference_summary)
        k2 = result.by_k[2]
        np.testing.assert_allclose(
            k2.memberships_mean.sum(axis=1).to_numpy(),
            np.ones(4),
            atol=1e-7,
        )
        self.assertEqual(k2.memberships_sd.shape, (4, 2))
        self.assertTrue(
            k2.component_stability.between(0, 1, inclusive="both").all()
        )
        self.assertEqual(result.selected_k, 2)
        self.assertIn("score_gain", result.model_summary.columns)

    def test_consensus_excludes_a_different_local_solution(self):
        analysis_counts = pd.DataFrame(
            [
                [100, 0, 0, 0],
                [90, 10, 0, 0],
                [0, 0, 100, 0],
                [0, 0, 90, 10],
            ],
            index=["a1", "a2", "b1", "b2"],
            columns=["AAA", "AAC", "CCC", "CCA"],
        )
        reference_summary = pd.DataFrame(index=analysis_counts.columns)
        cfg = default_config()["lda"]
        cfg.update(
            {
                "k_min": 2,
                "k_max": 2,
                "selected_k": 2,
                "runs": 4,
                "max_iter": 10,
                "top_kmers": 2,
                "stability_threshold": 0.90,
            }
        )

        class FakeLDA:
            def __init__(self, *, random_state: int, **kwargs):
                del kwargs
                self.random_state = random_state
                self.n_iter_ = 5
                self._outlier = False

            def fit_transform(self, values):
                del values
                run_index = self.random_state - (2 * 100_000) - 42
                self._outlier = run_index == 3
                if self._outlier:
                    self.components_ = np.array(
                        [[50, 0, 50, 0], [0, 50, 0, 50]],
                        dtype=float,
                    )
                    return np.array(
                        [[0, 1], [0, 1], [0, 1], [0, 1]],
                        dtype=float,
                    )
                self.components_ = np.array(
                    [[100, 0, 0, 0], [0, 0, 100, 0]],
                    dtype=float,
                )
                return np.array(
                    [[1, 0], [1, 0], [0, 1], [0, 1]],
                    dtype=float,
                )

            def score(self, values):
                del values
                return -200.0 if self._outlier else -100.0

            def perplexity(self, values):
                del values
                return 20.0 if self._outlier else 10.0

        with patch(
            "target_kmer_analysis.lda.LatentDirichletAllocation",
            FakeLDA,
        ):
            result = run_consensus_lda(
                analysis_counts,
                cfg,
                1,
                reference_summary,
            )

        consensus = result.by_k[2]
        self.assertEqual(consensus.retained_runs, 3)
        self.assertEqual(consensus.total_runs, 4)
        self.assertEqual(
            int(result.run_metrics["retained_for_consensus"].sum()),
            3,
        )
        excluded = result.run_metrics[
            ~result.run_metrics["retained_for_consensus"]
        ].iloc[0]
        self.assertEqual(
            excluded["consensus_exclusion_reason"],
            "outside_dominant_stable_cluster",
        )
        np.testing.assert_allclose(
            np.sort(consensus.memberships_mean.to_numpy(), axis=1),
            np.array([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=float),
        )
        np.testing.assert_allclose(consensus.memberships_sd.to_numpy(), 0.0)
        self.assertAlmostEqual(
            float(result.model_summary.loc[2, "consensus_fraction"]),
            0.75,
        )


if __name__ == "__main__":
    unittest.main()
