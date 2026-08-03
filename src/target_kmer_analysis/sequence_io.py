from __future__ import annotations

import csv
import gzip
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO

import pandas as pd

from .errors import TargetKmerError


FASTA_SUFFIXES = (".fa", ".fasta", ".fna", ".fas")
FASTQ_SUFFIXES = (".fq", ".fastq")
SUPPORTED_PATTERNS = (
    "*.fa",
    "*.fa.gz",
    "*.fasta",
    "*.fasta.gz",
    "*.fna",
    "*.fna.gz",
    "*.fas",
    "*.fas.gz",
    "*.fq",
    "*.fq.gz",
    "*.fastq",
    "*.fastq.gz",
)


@dataclass(frozen=True)
class SequenceRecord:
    identifier: str
    sequence: str
    qualities: tuple[int, ...] | None


@dataclass(frozen=True)
class SampleFile:
    sample_id: str
    path: Path
    metadata: dict[str, str]


def _open_text(path: Path) -> TextIO:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def detect_format(path: str | Path) -> str:
    p = Path(path)
    name = p.name.lower()
    bare = name[:-3] if name.endswith(".gz") else name
    if bare.endswith(FASTA_SUFFIXES):
        return "fasta"
    if bare.endswith(FASTQ_SUFFIXES):
        return "fastq"
    try:
        with _open_text(p) as handle:
            first = handle.read(1)
    except OSError as exc:
        raise TargetKmerError(f"Cannot read sequence file {p}: {exc}") from exc
    if first == ">":
        return "fasta"
    if first == "@":
        return "fastq"
    raise TargetKmerError(
        f"Cannot determine whether {p} is FASTA or FASTQ from its suffix/content."
    )


def iter_fasta(handle: TextIO, source: Path) -> Iterator[SequenceRecord]:
    identifier: str | None = None
    chunks: list[str] = []
    for line_number, raw in enumerate(handle, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if identifier is not None:
                yield SequenceRecord(identifier, "".join(chunks).upper(), None)
            identifier = line[1:].split()[0]
            if not identifier:
                raise TargetKmerError(
                    f"Empty FASTA identifier in {source} at line {line_number}."
                )
            chunks = []
        elif identifier is None:
            raise TargetKmerError(
                f"FASTA sequence precedes the first header in {source}."
            )
        else:
            chunks.append(line)
    if identifier is not None:
        yield SequenceRecord(identifier, "".join(chunks).upper(), None)


def iter_fastq(
    handle: TextIO,
    source: Path,
    phred_offset: int = 33,
) -> Iterator[SequenceRecord]:
    line_number = 0
    while True:
        header = handle.readline()
        line_number += 1
        if not header:
            return
        if not header.strip():
            continue
        if not header.startswith("@"):
            raise TargetKmerError(
                f"Expected '@' in FASTQ header at {source}:{line_number}."
            )
        identifier = header[1:].strip().split()[0]
        sequence_chunks: list[str] = []
        while True:
            line = handle.readline()
            line_number += 1
            if not line:
                raise TargetKmerError(f"Truncated FASTQ sequence in {source}.")
            if line.startswith("+"):
                break
            sequence_chunks.append(line.strip())
        sequence = "".join(sequence_chunks).upper()
        quality_chunks: list[str] = []
        quality_length = 0
        while quality_length < len(sequence):
            line = handle.readline()
            line_number += 1
            if not line:
                raise TargetKmerError(f"Truncated FASTQ quality in {source}.")
            q = line.rstrip("\r\n")
            quality_chunks.append(q)
            quality_length += len(q)
        quality_text = "".join(quality_chunks)
        if len(quality_text) != len(sequence):
            raise TargetKmerError(
                f"FASTQ sequence/quality lengths differ for {identifier} in {source}."
            )
        qualities = tuple(ord(char) - phred_offset for char in quality_text)
        if any(value < 0 for value in qualities):
            raise TargetKmerError(
                f"Quality character below the configured Phred offset in {source}."
            )
        yield SequenceRecord(identifier, sequence, qualities)


def iter_sequences(
    path: str | Path,
    phred_offset: int = 33,
) -> Iterator[SequenceRecord]:
    p = Path(path)
    fmt = detect_format(p)
    try:
        with _open_text(p) as handle:
            if fmt == "fasta":
                yield from iter_fasta(handle, p)
            else:
                yield from iter_fastq(handle, p, phred_offset=phred_offset)
    except OSError as exc:
        raise TargetKmerError(f"Cannot read {p}: {exc}") from exc


def strip_sequence_suffix(name: str) -> str:
    return re.sub(
        r"\.(?:fastq|fq|fasta|fa|fna|fas)(?:\.gz)?$",
        "",
        name,
        flags=re.IGNORECASE,
    )


def resolve_sample_files(input_cfg: dict) -> tuple[list[SampleFile], pd.DataFrame]:
    samples_path = input_cfg.get("samples")
    reads_dir = input_cfg.get("reads_dir")
    if samples_path:
        return _read_samples_table(Path(samples_path))
    if not reads_dir:
        raise TargetKmerError("Set input.samples or input.reads_dir.")
    directory = Path(reads_dir)
    if not directory.is_dir():
        raise TargetKmerError(f"Reads directory not found: {directory}")
    paths: set[Path] = set()
    for pattern in SUPPORTED_PATTERNS:
        paths.update(directory.glob(pattern))
    files = [
        SampleFile(strip_sequence_suffix(path.name), path.resolve(), {})
        for path in sorted(paths)
    ]
    if not files:
        raise TargetKmerError(f"No supported FASTA/FASTQ files found in {directory}.")
    metadata = pd.DataFrame(
        {"sample_id": [item.sample_id for item in files]}
    ).drop_duplicates()
    return files, metadata.set_index("sample_id")


def _read_samples_table(path: Path) -> tuple[list[SampleFile], pd.DataFrame]:
    if not path.is_file():
        raise TargetKmerError(f"Samples table not found: {path}")
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    files: list[SampleFile] = []
    metadata_by_sample: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        required = {"sample_id", "path"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise TargetKmerError(
                f"{path} must contain columns: sample_id and path."
            )
        for row_number, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            raw_path = (row.get("path") or "").strip()
            if not sample_id or not raw_path:
                raise TargetKmerError(
                    f"Missing sample_id/path in {path} at row {row_number}."
                )
            sequence_path = Path(raw_path).expanduser()
            if not sequence_path.is_absolute():
                sequence_path = (path.parent / sequence_path).resolve()
            if not sequence_path.is_file():
                raise TargetKmerError(
                    f"Sequence file for sample {sample_id} not found: {sequence_path}"
                )
            metadata = {
                key: (value or "").strip()
                for key, value in row.items()
                if key not in required
            }
            previous = metadata_by_sample.setdefault(sample_id, metadata)
            if previous != metadata:
                raise TargetKmerError(
                    f"Metadata differs between rows for sample_id '{sample_id}'."
                )
            files.append(SampleFile(sample_id, sequence_path, metadata))
    if not files:
        raise TargetKmerError(f"No samples found in {path}.")
    metadata = pd.DataFrame.from_dict(metadata_by_sample, orient="index")
    metadata.index.name = "sample_id"
    return files, metadata

