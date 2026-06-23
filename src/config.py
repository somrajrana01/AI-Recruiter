"""
config.py — Configuration loader for the Redrob Ranking Challenge.

Loads and validates settings.yaml, exposes a typed Config dataclass,
and provides a singleton accessor for use across all modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


# ---------------------------------------------------------------------------
# Sub-config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PathsConfig:
    data_dir: Path
    candidates_file: str
    output_dir: Path
    logs_dir: Path
    models_dir: Path

    @property
    def candidates_path(self) -> Path:
        return self.data_dir / self.candidates_file


@dataclass
class DatasetConfig:
    expected_count: int
    encoding: str
    stream_chunk_size: int
    reference_date: str


@dataclass
class NormalizationConfig:
    services_firms: List[str]


@dataclass
class JDConfig:
    retrieval_skills: List[str]
    core_ai_skills: List[str]
    supporting_skills: List[str]
    domain_evidence_keywords: List[str]
    production_keywords: List[str]
    ownership_verbs: List[str]
    title_tiers: dict
    ai_title_keywords: List[str]

    # Derived: all skill sets pre-lowercased and as frozensets for O(1) lookup
    retrieval_skills_set: frozenset = field(default_factory=frozenset)
    core_ai_skills_set: frozenset = field(default_factory=frozenset)
    supporting_skills_set: frozenset = field(default_factory=frozenset)
    domain_evidence_set: frozenset = field(default_factory=frozenset)
    production_set: frozenset = field(default_factory=frozenset)
    ownership_set: frozenset = field(default_factory=frozenset)
    all_jd_skills_set: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.retrieval_skills_set = frozenset(s.lower() for s in self.retrieval_skills)
        self.core_ai_skills_set = frozenset(s.lower() for s in self.core_ai_skills)
        self.supporting_skills_set = frozenset(s.lower() for s in self.supporting_skills)
        self.domain_evidence_set = frozenset(s.lower() for s in self.domain_evidence_keywords)
        self.production_set = frozenset(s.lower() for s in self.production_keywords)
        self.ownership_set = frozenset(s.lower() for s in self.ownership_verbs)
        self.all_jd_skills_set = (
            self.retrieval_skills_set
            | self.core_ai_skills_set
            | self.supporting_skills_set
        )


@dataclass
class GeographyConfig:
    preferred_cities: List[str]
    good_cities: List[str]

    preferred_cities_set: frozenset = field(default_factory=frozenset)
    good_cities_set: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.preferred_cities_set = frozenset(c.lower() for c in self.preferred_cities)
        self.good_cities_set = frozenset(c.lower() for c in self.good_cities)


@dataclass
class HoneypotConfig:
    exclusion_threshold: float
    yoe_discrepancy_years: float
    check_salary_inversion: bool
    expert_zero_duration_flag_score: float
    yoe_discrepancy_flag_score: float
    salary_inversion_flag_score: float
    endorsement_ratio_threshold: float
    endorsement_min_connections: int
    endorsement_flag_score: float


@dataclass
class LoggingConfig:
    level: str
    format: str
    datefmt: str
    file: str
    console: bool


@dataclass
class Config:
    paths: PathsConfig
    dataset: DatasetConfig
    normalization: NormalizationConfig
    jd: JDConfig
    geography: GeographyConfig
    honeypot: HoneypotConfig
    logging: LoggingConfig

    # Derived: services firm set for O(1) lookup
    services_firms_set: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.services_firms_set = frozenset(
            f.lower() for f in self.normalization.services_firms
        )


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

_config_instance: Optional[Config] = None
_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "settings.yaml"


def load_config(config_path: Optional[Path] = None) -> Config:
    """
    Load configuration from YAML file. Returns a fully validated Config object.

    Args:
        config_path: Path to settings.yaml. Defaults to configs/settings.yaml
                     relative to this file's project root.

    Returns:
        Config dataclass instance.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If required config keys are missing.
    """
    global _config_instance

    resolved = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH

    if not resolved.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {resolved}\n"
            f"Expected at: {resolved.absolute()}"
        )

    with open(resolved, "r", encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh)

    _validate_required_keys(raw)

    # --- Build paths config ---
    raw_paths = raw["paths"]
    # Resolve data_dir relative to config file location
    config_dir = resolved.parent
    project_root = config_dir.parent

    data_dir = Path(raw_paths["data_dir"])
    if not data_dir.is_absolute():
        data_dir = (project_root / data_dir).resolve()

    output_dir = Path(raw_paths["output_dir"])
    if not output_dir.is_absolute():
        output_dir = (project_root / output_dir).resolve()

    logs_dir = Path(raw_paths["logs_dir"])
    if not logs_dir.is_absolute():
        logs_dir = (project_root / logs_dir).resolve()

    models_dir = Path(raw_paths["models_dir"])
    if not models_dir.is_absolute():
        models_dir = (project_root / models_dir).resolve()

    paths_cfg = PathsConfig(
        data_dir=data_dir,
        candidates_file=raw_paths["candidates_file"],
        output_dir=output_dir,
        logs_dir=logs_dir,
        models_dir=models_dir,
    )

    # --- Build dataset config ---
    raw_ds = raw["dataset"]
    dataset_cfg = DatasetConfig(
        expected_count=int(raw_ds["expected_count"]),
        encoding=str(raw_ds["encoding"]),
        stream_chunk_size=int(raw_ds["stream_chunk_size"]),
        reference_date=str(raw_ds["reference_date"]),
    )

    # --- Build normalization config ---
    norm_cfg = NormalizationConfig(
        services_firms=[str(f) for f in raw["normalization"]["services_firms"]],
    )

    # --- Build JD config ---
    raw_jd = raw["jd"]
    jd_cfg = JDConfig(
        retrieval_skills=raw_jd["retrieval_skills"],
        core_ai_skills=raw_jd["core_ai_skills"],
        supporting_skills=raw_jd["supporting_skills"],
        domain_evidence_keywords=raw_jd["domain_evidence_keywords"],
        production_keywords=raw_jd["production_keywords"],
        ownership_verbs=raw_jd["ownership_verbs"],
        title_tiers=raw_jd["title_tiers"],
        ai_title_keywords=raw_jd["ai_title_keywords"],
    )

    # --- Build geography config ---
    raw_geo = raw["geography"]
    geo_cfg = GeographyConfig(
        preferred_cities=raw_geo["preferred_cities"],
        good_cities=raw_geo["good_cities"],
    )

    # --- Build honeypot config ---
    raw_hp = raw["honeypot"]
    hp_cfg = HoneypotConfig(
        exclusion_threshold=float(raw_hp["exclusion_threshold"]),
        yoe_discrepancy_years=float(raw_hp["yoe_discrepancy_years"]),
        check_salary_inversion=bool(raw_hp["check_salary_inversion"]),
        expert_zero_duration_flag_score=float(raw_hp["expert_zero_duration_flag_score"]),
        yoe_discrepancy_flag_score=float(raw_hp["yoe_discrepancy_flag_score"]),
        salary_inversion_flag_score=float(raw_hp["salary_inversion_flag_score"]),
        endorsement_ratio_threshold=float(raw_hp["endorsement_ratio_threshold"]),
        endorsement_min_connections=int(raw_hp["endorsement_min_connections"]),
        endorsement_flag_score=float(raw_hp["endorsement_flag_score"]),
    )

    # --- Build logging config ---
    raw_log = raw["logging"]
    log_cfg = LoggingConfig(
        level=str(raw_log["level"]),
        format=str(raw_log["format"]),
        datefmt=str(raw_log["datefmt"]),
        file=str(raw_log["file"]),
        console=bool(raw_log["console"]),
    )

    config = Config(
        paths=paths_cfg,
        dataset=dataset_cfg,
        normalization=norm_cfg,
        jd=jd_cfg,
        geography=geo_cfg,
        honeypot=hp_cfg,
        logging=log_cfg,
    )

    _config_instance = config
    return config


def get_config() -> Config:
    """
    Return the singleton Config instance. Loads defaults if not yet loaded.

    Returns:
        Config instance.
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    return _config_instance


def _validate_required_keys(raw: dict) -> None:
    """Raise ValueError if any required top-level section is missing."""
    required = ["paths", "dataset", "normalization", "jd", "geography", "honeypot", "logging"]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(
            f"Configuration file is missing required sections: {missing}"
        )
