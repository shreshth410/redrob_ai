# Redrob AI — Intelligent Candidate Discovery & Ranking Challenge

> Four ranking approaches for the Redrob Hackathon: given **50,000+ candidate profiles** and a Senior AI Engineer job description, rank the **top 100 best-fit candidates** with explainable reasoning.

## Quick Start

```bash
# Run the best-performing ranker on sample data
python rank_v4_rerank.py sample_candidates.json submission.csv

# Run on the full dataset
python rank_v4_rerank.py candidates.jsonl submission.csv

# Validate the output
python validate_submission.py submission.csv

# Evaluate & compare all rankers
python evaluate.py sample_candidates.json submission_v1.csv submission_v2.csv submission_v3.csv submission_v4.csv
```

## The Challenge

Redrob AI provides a dataset of candidate profiles (with career history, skills, education, certifications, and 23 behavioral signals) and a detailed job description for a **Senior AI Engineer**. The task is to:

1. Parse and understand the JD's explicit *and implicit* requirements
2. Score candidates on relevance, trustworthiness, and availability
3. Detect "honeypot" candidates (keyword stuffers with mismatched career histories)
4. Output a ranked CSV of the top 100 candidates with reasoning

### Key Constraints

- **CPU only** — no GPU inference allowed
- **No network** — no API calls during ranking
- **< 5 minutes** runtime on 16GB RAM
- **Zero external ML dependencies** — all scripts use only Python stdlib

## Ranking Approaches

| Script | Approach | Strength |
|--------|----------|----------|
| `rank_v1_heuristic.py` | Rule-based weighted scoring | Fast, interpretable baseline |
| `rank_v2_tfidf.py` | TF-IDF cosine similarity + behavioral multiplier | Captures text semantics |
| `rank_v3_bm25_hybrid.py` | BM25 retrieval (35%) + 12 engineered features (65%) | Balanced text + structured |
| `rank_v4_rerank.py` | **Two-stage: BM25 → detailed re-ranking** | Anti-honeypot, cross-feature interactions |

### Why V4 is the Recommended Approach

The JD explicitly warns: *"The right answer is not 'find candidates whose skills section contains the most AI keywords.' That's a trap."*

V4 addresses this with:

- **Anti-honeypot detection** — penalizes non-tech titles with suspiciously many AI skills, zero-endorsement skill stuffing, and career descriptions that contradict listed skills
- **Cross-feature interactions** — AI title × strong skills = multiplicative bonus; career quality × skill trust = bonus
- **Career trajectory analysis** — checks for production deployment keywords in job descriptions, product vs consulting company ratio
- **Behavioral signal integration** — response rate, activity recency, notice period, GitHub activity, location compatibility

## Evaluation

Since no ground-truth labels exist, `evaluate.py` uses proxy signals:

```
📋 TITLE DISTRIBUTION — What % are AI/ML vs non-tech?
📊 EXPERIENCE BAND   — Clustering around the JD's 5-9yr sweet spot?
📡 BEHAVIORAL SIGNALS — Avg response rate, recency, GitHub
🍯 HONEYPOT DETECTION — Flagged suspects in rankings
🔀 CROSS-RANKER OVERLAP — Jaccard similarity at top-K
📊 SPEARMAN CORRELATION — Rank ordering agreement
🎯 CONSENSUS CANDIDATES — Highest-confidence picks all rankers agree on
```

## Project Structure

```
├── candidates.jsonl              # Full dataset (~487MB, gitignored)
├── sample_candidates.json        # 50-candidate sample for testing
├── candidate_schema.json         # JSON schema for candidate profiles
├── job_description.docx          # Target job description
├── redrob_signals_doc.docx       # Behavioral signals documentation
├── submission_spec.docx          # Challenge rules & constraints
├── README.docx                   # Original challenge README
│
├── rank_v1_heuristic.py          # Approach 1: Rule-based heuristic
├── rank_v2_tfidf.py              # Approach 2: TF-IDF similarity
├── rank_v3_bm25_hybrid.py        # Approach 3: BM25 + feature hybrid
├── rank_v4_rerank.py             # Approach 4: Two-stage re-ranker ⭐
├── evaluate.py                   # Evaluation & comparison suite
├── validate_submission.py        # Official submission validator
│
├── sample_submission.csv         # Example output format
├── submission_metadata_template.yaml  # Metadata template to fill out
└── .gitignore
```

## Usage

All ranker scripts share the same interface:

```bash
python rank_v<N>_<name>.py <candidates_file> [output.csv]
```

| Argument | Description |
|----------|-------------|
| `candidates_file` | Path to `.json` or `.jsonl` candidate data |
| `output.csv` | Output path (defaults to `submission_v<N>_<name>.csv`) |

## Dependencies

**None.** All scripts use Python 3.10+ standard library only (json, csv, math, re, collections, datetime, pathlib).

## License

This repository is part of a hackathon submission. All code is original work.
