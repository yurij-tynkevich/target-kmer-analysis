from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/target-kmer-matplotlib")

from . import __version__
from .config import default_config, load_config, write_config
from .errors import TargetKmerError
from .workflow import (
    run_full_workflow,
    run_lda_stage,
    run_matrix_stage,
    run_pca_stage,
)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--output", help="Override output.directory")
    parser.add_argument("--threads", type=int, help="Override compute.threads")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace output files belonging to the requested stage",
    )


def _add_matrix_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--references", help="Override input.references")
    parser.add_argument("--reads-dir", help="Override input.reads_dir")
    parser.add_argument("--samples", help="Override input.samples")
    parser.add_argument("--k", type=int, help="Override kmer.k")
    parser.add_argument(
        "--sampling",
        choices=["overlapping", "bidirectional_end_anchored"],
        help="Override kmer.sampling",
    )
    parser.add_argument(
        "--quality",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable FASTQ Phred-window filtering",
    )
    parser.add_argument(
        "--min-base-quality",
        type=int,
        help="Override quality.min_base_quality",
    )


def _add_lda_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--selected-k", type=int, help="Override lda.selected_k")
    parser.add_argument("--runs", type=int, help="Override lda.runs")
    parser.add_argument("--seed", type=int, help="Override lda.base_seed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="target-kmer-analysis",
        description=(
            "Reference-targeted k-mer matrices, Hellinger PCA, and consensus LDA"
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init",
        help="Write an annotated default configuration",
    )
    init_parser.add_argument(
        "--output",
        default="target_kmer_config.yaml",
        help="Configuration path to create",
    )
    init_parser.add_argument("--force", action="store_true")

    run_parser = subparsers.add_parser("run", help="Run matrix, PCA, and LDA")
    _add_common_arguments(run_parser)
    _add_matrix_overrides(run_parser)
    _add_lda_overrides(run_parser)

    matrix_parser = subparsers.add_parser(
        "matrix",
        help="Build raw, weighted, and normalized target-k-mer matrices",
    )
    _add_common_arguments(matrix_parser)
    _add_matrix_overrides(matrix_parser)

    pca_parser = subparsers.add_parser(
        "pca",
        help="Run Hellinger PCA from an existing matrix stage",
    )
    _add_common_arguments(pca_parser)

    lda_parser = subparsers.add_parser(
        "lda",
        help="Run repeated consensus LDA from an existing matrix stage",
    )
    _add_common_arguments(lda_parser)
    _add_lda_overrides(lda_parser)
    return parser


def _nested_override(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    if value is None:
        return
    cursor = target
    for key in path[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[path[-1]] = value


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = {}
    mapping = {
        "output": ("output", "directory"),
        "threads": ("compute", "threads"),
        "references": ("input", "references"),
        "reads_dir": ("input", "reads_dir"),
        "samples": ("input", "samples"),
        "k": ("kmer", "k"),
        "sampling": ("kmer", "sampling"),
        "quality": ("quality", "enabled"),
        "min_base_quality": ("quality", "min_base_quality"),
        "selected_k": ("lda", "selected_k"),
        "runs": ("lda", "runs"),
        "seed": ("lda", "base_seed"),
    }
    for argument, path in mapping.items():
        _nested_override(result, path, getattr(args, argument, None))
    return result


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging()
    try:
        if args.command == "init":
            output = Path(args.output)
            if output.exists() and not args.force:
                raise TargetKmerError(
                    f"Configuration already exists: {output}. Use --force."
                )
            output.parent.mkdir(parents=True, exist_ok=True)
            write_config(default_config(), output)
            print(f"Configuration written: {output}")
            return 0

        cfg = load_config(args.config, overrides=_overrides(args))
        if args.command == "run":
            run_full_workflow(cfg, force=args.force)
        elif args.command == "matrix":
            run_matrix_stage(cfg, force=args.force)
        elif args.command == "pca":
            run_pca_stage(cfg, force=args.force)
        elif args.command == "lda":
            run_lda_stage(cfg, force=args.force)
        else:
            parser.error(f"Unknown command: {args.command}")
        print(f"Completed: {cfg['output']['directory']}")
        return 0
    except TargetKmerError as exc:
        logging.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logging.error("Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
