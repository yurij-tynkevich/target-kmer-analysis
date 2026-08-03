from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .errors import TargetKmerError
from .sequence_io import iter_sequences


DNA_COMPLEMENT = str.maketrans("ACGT", "TGCA")
VALID_DNA = frozenset("ACGT")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(DNA_COMPLEMENT)[::-1]


def canonical_kmer(kmer: str) -> tuple[str, str]:
    rc = reverse_complement(kmer)
    if kmer < rc:
        return kmer, "+"
    if rc < kmer:
        return rc, "-"
    return kmer, "palindromic"


@dataclass(frozen=True)
class KmerOccurrence:
    kmer: str
    reference_id: str
    start: int
    end: int
    strand: str
    anchor: str
    reference_length: int
    distance_to_nearest_end: int
    edge_associated: bool


@dataclass
class ReferenceKmers:
    kmers: list[str]
    occurrences: pd.DataFrame
    summary: pd.DataFrame


def _sampling_layers(anchors: pd.Series) -> set[str]:
    layers: set[str] = set()
    for anchor in anchors.astype(str):
        if anchor == "both":
            layers.update(("5prime", "3prime"))
        else:
            layers.add(anchor)
    return layers


def sampling_positions(length: int, k: int, mode: str) -> dict[int, set[str]]:
    last = length - k
    if last < 0:
        return {}
    if mode == "overlapping":
        return {start: {"overlapping"} for start in range(last + 1)}
    if mode != "bidirectional_end_anchored":
        raise TargetKmerError(f"Unsupported k-mer sampling mode: {mode}")
    positions: dict[int, set[str]] = {}
    for start in range(0, last + 1, k):
        positions.setdefault(start, set()).add("5prime")
    for start in range(last, -1, -k):
        positions.setdefault(start, set()).add("3prime")
    return positions


def extract_reference_kmers(
    fasta_path: str | Path,
    k: int,
    sampling: str = "overlapping",
    canonical: bool = True,
) -> ReferenceKmers:
    path = Path(fasta_path)
    if not path.is_file():
        raise TargetKmerError(f"Reference FASTA not found: {path}")
    occurrences: list[KmerOccurrence] = []
    seen_ids: set[str] = set()
    record_count = 0
    for record in iter_sequences(path):
        record_count += 1
        if record.qualities is not None:
            raise TargetKmerError("input.references must be a FASTA file.")
        if record.identifier in seen_ids:
            raise TargetKmerError(
                f"Duplicate reference identifier: {record.identifier}"
            )
        seen_ids.add(record.identifier)
        sequence = record.sequence
        if len(sequence) < k:
            raise TargetKmerError(
                f"Reference '{record.identifier}' is shorter than k={k}."
            )
        invalid = sorted(set(sequence) - VALID_DNA)
        if invalid:
            raise TargetKmerError(
                f"Reference '{record.identifier}' contains non-ACGT symbols: "
                f"{''.join(invalid)}"
            )
        positions = sampling_positions(len(sequence), k, sampling)
        for start0 in sorted(positions):
            observed = sequence[start0 : start0 + k]
            if canonical:
                feature, strand = canonical_kmer(observed)
            else:
                feature, strand = observed, "+"
            distance = min(start0, len(sequence) - (start0 + k))
            anchors = positions[start0]
            anchor = "both" if len(anchors) > 1 else next(iter(anchors))
            occurrences.append(
                KmerOccurrence(
                    kmer=feature,
                    reference_id=record.identifier,
                    start=start0 + 1,
                    end=start0 + k,
                    strand=strand,
                    anchor=anchor,
                    reference_length=len(sequence),
                    distance_to_nearest_end=distance,
                    edge_associated=distance < (k - 1),
                )
            )
    if record_count == 0:
        raise TargetKmerError(f"No reference sequences found in {path}.")
    occurrence_df = pd.DataFrame(asdict(item) for item in occurrences)
    if occurrence_df.empty:
        raise TargetKmerError("No reference k-mers were generated.")
    occurrence_df["occurrences_in_reference"] = (
        occurrence_df.groupby(["kmer", "reference_id"])["start"].transform("size")
    )
    occurrence_df["number_of_references"] = occurrence_df.groupby("kmer")[
        "reference_id"
    ].transform("nunique")

    summary_rows = []
    for kmer, group in occurrence_df.groupby("kmer", sort=True):
        edge_values = group["edge_associated"].astype(bool)
        sampling_layers = _sampling_layers(group["anchor"])
        sampling_weight = max(
            len(_sampling_layers(reference_group["anchor"]))
            for _, reference_group in group.groupby("reference_id", sort=False)
        )
        summary_rows.append(
            {
                "kmer": kmer,
                "occurrences_in_references": int(len(group)),
                "number_of_references": int(group["reference_id"].nunique()),
                "references": ";".join(sorted(group["reference_id"].unique())),
                "sampling_layers": ";".join(sorted(sampling_layers)),
                "sampling_weight": int(sampling_weight),
                "minimum_edge_distance": int(
                    group["distance_to_nearest_end"].min()
                ),
                "any_edge_occurrence": bool(edge_values.any()),
                "all_occurrences_edge_associated": bool(edge_values.all()),
            }
        )
    summary = pd.DataFrame(summary_rows).set_index("kmer")
    return ReferenceKmers(
        kmers=summary.index.tolist(),
        occurrences=occurrence_df.sort_values(
            ["kmer", "reference_id", "start"]
        ).reset_index(drop=True),
        summary=summary,
    )
