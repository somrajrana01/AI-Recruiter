# Redrob Intelligent Candidate Discovery & Ranking

## Reproduce Command

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

## Phase 1 (implemented) — Load & Prepare

```bash
cd redrob_ranker
python main.py --sample 500          # Quick test: first 500 candidates
python main.py                        # Full run: 100K candidates
python main.py --log-level DEBUG      # Verbose output
```

## Run Tests

```bash
cd redrob_ranker
pytest tests/ -v
```

## Run Individual Test Files

```bash
pytest tests/test_schema_validator.py -v
pytest tests/test_parsers.py -v
pytest tests/test_normalizer.py -v
pytest tests/test_honeypot.py -v
pytest tests/test_features.py -v
```

## Project Structure

```
redrob_ranker/
├── main.py                    # Entry point
├── rank.py                    # Submission entry point (Phase 2)
├── requirements.txt
├── README.md
├── configs/
│   └── settings.yaml          # All configuration
├── src/
│   ├── __init__.py
│   ├── config.py              # Config loader + typed dataclasses
│   ├── logger.py              # Logging setup + ProgressLogger
│   ├── models.py              # CandidateProfile and sub-models
│   ├── schema_validator.py    # Fast structural validation
│   ├── parsers.py             # Section parsers (career, skills, signals, etc.)
│   ├── normalizer.py          # Derived field computation
│   ├── loader.py              # Streaming JSONL loader (Stage 0+1)
│   ├── honeypot.py            # Honeypot detection engine (Stage 2)
│   ├── pipeline.py            # Stage orchestrator
│   ├── utils.py               # Shared utilities
│   └── features/
│       ├── __init__.py
│       ├── base.py            # FeatureExtractor base + FeatureRegistry
│       ├── career_evidence.py # F1–F7: Career evidence features
│       ├── skills.py          # F8–F11: Skill features
│       ├── experience.py      # F12–F14: Experience features
│       ├── behavioral.py      # F15–F17: Behavioral signal features
│       ├── trust.py           # F18: Trust/external validation
│       ├── availability.py    # F19–F20: Notice period + geography
│       └── consistency.py     # F21–F23: Consistency + seniority
├── tests/
│   ├── __init__.py
│   ├── test_schema_validator.py
│   ├── test_parsers.py
│   ├── test_normalizer.py
│   ├── test_honeypot.py
│   └── test_features.py
├── outputs/                   # Submission CSV written here
├── logs/                      # Log files written here
└── models/                    # Pre-computed models/embeddings (Phase 2)
```

## Compute Constraints

- CPU only (no GPU)
- ≤16 GB RAM
- ≤5 minutes total runtime
- No network access during ranking
