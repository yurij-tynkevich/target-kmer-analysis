import tempfile
import unittest
from pathlib import Path

from target_kmer_analysis.errors import TargetKmerError
from target_kmer_analysis.kmers import (
    canonical_kmer,
    extract_reference_kmers,
    sampling_positions,
)


class KmerTests(unittest.TestCase):
    def test_canonical_kmer(self):
        self.assertEqual(canonical_kmer("TTT"), ("AAA", "-"))
        self.assertEqual(canonical_kmer("AAA"), ("AAA", "+"))

    def test_bidirectional_positions(self):
        observed = sampling_positions(10, 3, "bidirectional_end_anchored")
        self.assertEqual(set(observed), {0, 1, 3, 4, 6, 7})
        self.assertEqual(observed[0], {"5prime"})
        self.assertEqual(observed[7], {"3prime"})
        exact = sampling_positions(9, 3, "bidirectional_end_anchored")
        self.assertEqual(set(exact), {0, 3, 6})
        self.assertTrue(all(value == {"5prime", "3prime"} for value in exact.values()))

    def test_reference_occurrence_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.fa"
            reference.write_text(">ref1\nACGTACGT\n", encoding="utf-8")
            result = extract_reference_kmers(reference, 3, "overlapping", True)
            self.assertEqual(len(result.occurrences), 6)
            self.assertEqual(
                sorted(result.occurrences["start"].tolist()),
                [1, 2, 3, 4, 5, 6],
            )
            self.assertTrue(
                {
                    "minimum_edge_distance",
                    "all_occurrences_edge_associated",
                    "sampling_weight",
                }.issubset(result.summary.columns)
            )

    def test_bidirectional_sampling_weights_preserve_both_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.fa"
            reference.write_text(
                ">length_divisible_by_k\nAAACCCGGG\n"
                ">length_not_divisible_by_k\nAAACCCGGGT\n",
                encoding="utf-8",
            )
            result = extract_reference_kmers(
                reference,
                3,
                "bidirectional_end_anchored",
                canonical=False,
            )
            self.assertEqual(int(result.summary.loc["AAA", "sampling_weight"]), 2)
            self.assertEqual(int(result.summary.loc["CCC", "sampling_weight"]), 2)
            self.assertEqual(int(result.summary.loc["GGG", "sampling_weight"]), 2)
            self.assertEqual(int(result.summary.loc["AAC", "sampling_weight"]), 1)
            self.assertEqual(int(result.summary.loc["CCG", "sampling_weight"]), 1)
            self.assertEqual(int(result.summary.loc["GGT", "sampling_weight"]), 1)

    def test_repeated_references_do_not_increase_sampling_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.fa"
            reference.write_text(
                ">ref1\nAAACCCGGG\n>ref2\nAAACCCGGG\n",
                encoding="utf-8",
            )
            result = extract_reference_kmers(
                reference,
                3,
                "bidirectional_end_anchored",
                canonical=False,
            )
            self.assertTrue((result.summary["sampling_weight"] == 2).all())

    def test_opposite_anchors_in_different_references_are_not_combined(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.fa"
            reference.write_text(
                ">five_prime_only\nAAACCCGGGT\n"
                ">three_prime_only\nCCCGGGGAAA\n",
                encoding="utf-8",
            )
            result = extract_reference_kmers(
                reference,
                3,
                "bidirectional_end_anchored",
                canonical=False,
            )
            self.assertEqual(
                result.summary.loc["AAA", "sampling_layers"],
                "3prime;5prime",
            )
            self.assertEqual(int(result.summary.loc["AAA", "sampling_weight"]), 1)

    def test_invalid_reference_alphabet_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.fa"
            reference.write_text(">ref1\nAACNAA\n", encoding="utf-8")
            with self.assertRaises(TargetKmerError):
                extract_reference_kmers(reference, 3)


if __name__ == "__main__":
    unittest.main()
