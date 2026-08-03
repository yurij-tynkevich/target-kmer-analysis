from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from .errors import TargetKmerError


def default_config() -> dict[str, Any]:
    text = (
        resources.files("target_kmer_analysis")
        .joinpath("default_config.yaml")
        .read_text(encoding="utf-8")
    )
    return yaml.safe_load(text)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_path(value: str | None, base: Path) -> str | None:
    if value in (None, ""):
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (base / path).resolve())


def load_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise TargetKmerError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8-sig") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise TargetKmerError("The YAML configuration root must be a mapping.")
    cfg = _deep_merge(default_config(), loaded)
    if overrides:
        cfg = _deep_merge(cfg, overrides)

    base = path.parent
    cfg["input"]["references"] = _resolve_path(cfg["input"]["references"], base)
    cfg["input"]["reads_dir"] = _resolve_path(cfg["input"]["reads_dir"], base)
    cfg["input"]["samples"] = _resolve_path(cfg["input"]["samples"], base)
    cfg["output"]["directory"] = _resolve_path(cfg["output"]["directory"], base)
    cfg["_config_path"] = str(path)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    try:
        k = int(cfg["kmer"]["k"])
        sampling = str(cfg["kmer"]["sampling"])
        logic = str(cfg["kmer"]["filter_logic"])
        threads = int(cfg["compute"]["threads"])
        q = int(cfg["quality"]["min_base_quality"])
        offset = int(cfg["quality"]["phred_offset"])
        pca_components = int(cfg["pca"]["n_components"])
        k_min = int(cfg["lda"]["k_min"])
        k_max = int(cfg["lda"]["k_max"])
        runs = int(cfg["lda"]["runs"])
        max_iter = int(cfg["lda"]["max_iter"])
        stability_threshold = float(cfg["lda"]["stability_threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TargetKmerError(f"Invalid configuration value: {exc}") from exc

    sampling_aliases = {
        "bidirectional_nonoverlapping": "bidirectional_end_anchored",
        "bidirectional_end-anchored": "bidirectional_end_anchored",
    }
    cfg["kmer"]["sampling"] = sampling_aliases.get(sampling, sampling)
    if k < 1:
        raise TargetKmerError("kmer.k must be at least 1.")
    if cfg["kmer"]["sampling"] not in {
        "overlapping",
        "bidirectional_end_anchored",
    }:
        raise TargetKmerError(
            "kmer.sampling must be 'overlapping' or "
            "'bidirectional_end_anchored'."
        )
    if logic not in {"all", "any"}:
        raise TargetKmerError("kmer.filter_logic must be 'all' or 'any'.")
    for key in (
        "min_total_count",
        "min_count_in_any_sample",
        "min_samples_present",
    ):
        if int(cfg["kmer"][key]) < 0:
            raise TargetKmerError(f"kmer.{key} cannot be negative.")
    if threads < 1:
        raise TargetKmerError("compute.threads must be at least 1.")
    if q < 0:
        raise TargetKmerError("quality.min_base_quality cannot be negative.")
    if offset not in {33, 64}:
        raise TargetKmerError("quality.phred_offset must be 33 or 64.")
    if pca_components < 1:
        raise TargetKmerError("pca.n_components must be at least 1.")
    if k_min < 1 or k_max < k_min:
        raise TargetKmerError("lda requires 1 <= k_min <= k_max.")
    if runs < 1 or max_iter < 1:
        raise TargetKmerError("lda.runs and lda.max_iter must be at least 1.")
    if not 0 < stability_threshold <= 1:
        raise TargetKmerError(
            "lda.stability_threshold must be greater than 0 and at most 1."
        )
    if cfg["lda"]["learning_method"] not in {"batch", "online"}:
        raise TargetKmerError("lda.learning_method must be 'batch' or 'online'.")
    selected = cfg["lda"].get("selected_k")
    if selected is not None and not k_min <= int(selected) <= k_max:
        raise TargetKmerError("lda.selected_k must lie within k_min..k_max.")
    order_by = cfg["lda"].get("order_by_k")
    if order_by is not None and not k_min <= int(order_by) <= k_max:
        raise TargetKmerError("lda.order_by_k must lie within k_min..k_max.")
    for plot_k in cfg["lda"].get("plot_k", []):
        if not k_min <= int(plot_k) <= k_max:
            raise TargetKmerError("Every lda.plot_k value must lie within k_min..k_max.")
    formats = cfg["plots"].get("formats", [])
    allowed_formats = {"png", "svg", "pdf"}
    if not formats or any(str(x).lower() not in allowed_formats for x in formats):
        raise TargetKmerError("plots.formats may contain png, svg, and/or pdf.")


def write_config(cfg: dict[str, Any], path: str | Path) -> None:
    public = {key: value for key, value in cfg.items() if not key.startswith("_")}
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(public, handle, sort_keys=False, allow_unicode=True)
