#!/usr/bin/env python3
"""
Approach 1 — Rule-Based Heuristic Ranker
=========================================
Scores candidates using explicit, hand-tuned rules derived from reading the JD.

Scoring pillars:
  1. Title & Role Relevance   (0-25 pts)  — current/past titles close to AI/ML eng
  2. Skill-Match Quality      (0-25 pts)  — JD-required skills, weighted by trust
  3. Experience Band          (0-15 pts)  — sweet spot is 5-9 years
  4. Career-History Depth     (0-15 pts)  — product-co experience, not just consulting
  5. Behavioral Signals       (0-20 pts)  — response rate, activity, availability

Total raw score is 0-100, normalized to 0-1 for output.
"""

import csv
import json
import sys
import re
from pathlib import Path
from datetime import datetime, date

# ─── JD-Derived Constants ────────────────────────────────────────────────────

# Titles that strongly signal relevance for "Senior AI Engineer"
HIGH_RELEVANCE_TITLES = [
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "senior ai engineer", "senior ml engineer",
    "senior machine learning engineer", "applied scientist",
    "research engineer", "nlp engineer", "deep learning engineer",
    "search engineer", "ranking engineer", "recommendation engineer",
    "senior data scientist", "staff engineer", "principal engineer",
]

MEDIUM_RELEVANCE_TITLES = [
    "software engineer", "backend engineer", "data engineer",
    "full stack engineer", "platform engineer", "analytics engineer",
    "junior ml engineer", "junior data scientist", "devops engineer",
    "site reliability engineer", "infrastructure engineer",
]

# Titles that indicate non-technical / mismatched roles
LOW_RELEVANCE_TITLES = [
    "hr manager", "marketing manager", "sales executive",
    "content writer", "graphic designer", "accountant",
    "operations manager", "customer support", "project manager",
    "civil engineer", "mechanical engineer", "business analyst",
]

# Skills the JD explicitly requires or values
CORE_SKILLS = {
    # Embeddings & retrieval — "things you absolutely need"
    "sentence-transformers", "openai embeddings", "bge", "e5",
    "embeddings", "semantic search", "information retrieval",
    # Vector DBs / hybrid search — "things you absolutely need"
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "vector database",
    # Python ecosystem — "strong python"
    "python", "pytorch", "tensorflow", "scikit-learn", "numpy",
    "pandas", "fastapi", "flask", "django",
    # Ranking / evaluation — "evaluation frameworks"
    "ranking", "ndcg", "mrr", "a/b testing", "recommendation systems",
    # ML/AI core
    "nlp", "deep learning", "machine learning", "neural networks",
    "transformers", "hugging face", "huggingface",
    "fine-tuning llms", "lora", "qlora", "peft",
    "rag", "retrieval augmented generation",
    # Infrastructure / data
    "docker", "kubernetes", "aws", "gcp", "azure",
    "spark", "airflow", "kafka", "mlflow",
    "weights & biases", "wandb", "bentoml", "mlops",
    # Broader AI
    "computer vision", "image classification", "gans",
    "speech recognition", "tts", "statistical modeling",
    "xgboost", "lightgbm", "feature engineering",
}

# The JD explicitly says these employers are red-flag
CONSULTING_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis",
    "l&t infotech", "ltimindtree",
}

TODAY = date.today()


# ─── Helper functions ────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase and strip for comparison."""
    return text.strip().lower()


def title_score(candidate: dict) -> float:
    """Score 0-25 based on how well the candidate's titles match the JD."""
    score = 0.0
    titles_seen = set()

    # Current title
    current = normalize(candidate["profile"]["current_title"])
    titles_seen.add(current)

    if any(t in current for t in HIGH_RELEVANCE_TITLES):
        score += 15.0
    elif any(t in current for t in MEDIUM_RELEVANCE_TITLES):
        score += 8.0
    elif any(t in current for t in LOW_RELEVANCE_TITLES):
        score += 1.0  # token credit — title is mismatched

    # Career history titles — past AI/ML roles matter
    for job in candidate.get("career_history", []):
        t = normalize(job["title"])
        if t in titles_seen:
            continue
        titles_seen.add(t)
        if any(ht in t for ht in HIGH_RELEVANCE_TITLES):
            score += 5.0  # past relevant role
        elif any(mt in t for mt in MEDIUM_RELEVANCE_TITLES):
            score += 2.0

    return min(score, 25.0)


def skill_score(candidate: dict) -> float:
    """
    Score 0-25 based on matching JD-required skills.
    Skills are weighted by a "trust" multiplier: endorsements + duration.
    A skill with 0 endorsements and < 6 months duration is suspicious.
    """
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0

    matched_score = 0.0
    matched_count = 0

    for s in skills:
        name = normalize(s["name"])
        if name in CORE_SKILLS:
            # Base: skill is present (1 pt)
            base = 1.0

            # Trust multiplier: endorsements (0-1) + duration (0-1)
            endorsements = s.get("endorsements", 0)
            duration = s.get("duration_months", 0)

            endorse_trust = min(endorsements / 20.0, 1.0)  # 20+ endorsements = max
            duration_trust = min(duration / 24.0, 1.0)      # 24+ months = max

            trust = 0.3 + 0.35 * endorse_trust + 0.35 * duration_trust
            # trust ranges from 0.3 (no endorsements, no duration) to 1.0

            matched_score += base * trust
            matched_count += 1

    # Also check skill_assessment_scores from redrob signals
    assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})
    for skill_name, score_val in assessments.items():
        if normalize(skill_name) in CORE_SKILLS and score_val >= 60:
            matched_score += 0.5  # verified assessment bonus

    # Normalize: realistically a great candidate might match 8-12 core skills
    return min(matched_score * (25.0 / 10.0), 25.0)


def experience_score(candidate: dict) -> float:
    """Score 0-15 based on years of experience relative to JD sweet spot (5-9 yrs)."""
    yoe = candidate["profile"].get("years_of_experience", 0)

    if 5.0 <= yoe <= 9.0:
        return 15.0
    elif 4.0 <= yoe < 5.0 or 9.0 < yoe <= 12.0:
        return 10.0
    elif 3.0 <= yoe < 4.0 or 12.0 < yoe <= 15.0:
        return 6.0
    elif yoe < 3.0:
        return 2.0
    else:  # > 15 years
        return 4.0


def career_history_score(candidate: dict) -> float:
    """
    Score 0-15 based on career trajectory quality.
    - Penalize if ALL experience is at consulting/services companies
    - Reward product-company experience
    - Reward career progression (junior -> senior titles)
    - Check for production deployment signals in descriptions
    """
    history = candidate.get("career_history", [])
    if not history:
        return 0.0

    score = 0.0
    all_consulting = True
    has_production_signal = False

    production_keywords = [
        "production", "deployed", "shipped", "real users", "scale",
        "a/b test", "pipeline", "ranking", "recommendation",
        "search", "retrieval", "embedding", "inference",
        "ml model", "machine learning", "data pipeline",
    ]

    for job in history:
        company = normalize(job.get("company", ""))

        # Check if product company
        if company not in CONSULTING_COMPANIES:
            all_consulting = False
            score += 2.0  # product-co bonus

        # Check for production signals in description
        desc = normalize(job.get("description", ""))
        if any(kw in desc for kw in production_keywords):
            has_production_signal = True
            score += 2.0

    if all_consulting and len(history) >= 2:
        score -= 5.0  # JD explicitly flags this

    if has_production_signal:
        score += 3.0  # bonus for verified production experience

    return max(min(score, 15.0), 0.0)


def behavioral_score(candidate: dict) -> float:
    """
    Score 0-20 based on Redrob behavioral signals.
    A perfect-on-paper candidate who is unresponsive/inactive is worthless.
    """
    signals = candidate.get("redrob_signals", {})
    score = 0.0

    # 1. Recruiter response rate (0-5 pts) — critical signal
    response_rate = signals.get("recruiter_response_rate", 0)
    score += response_rate * 5.0

    # 2. Activity recency (0-4 pts)
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days_inactive = (TODAY - la).days
            if days_inactive <= 7:
                score += 4.0
            elif days_inactive <= 30:
                score += 3.0
            elif days_inactive <= 90:
                score += 2.0
            elif days_inactive <= 180:
                score += 1.0
            # > 180 days → 0 pts (effectively dead profile)
        except ValueError:
            pass

    # 3. Open to work (0-2 pts)
    if signals.get("open_to_work_flag", False):
        score += 2.0

    # 4. Interview completion rate (0-2 pts)
    icr = signals.get("interview_completion_rate", 0)
    score += icr * 2.0

    # 5. Notice period (0-2 pts) — JD says sub-30 days preferred
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        score += 2.0
    elif notice <= 60:
        score += 1.0

    # 6. Profile completeness (0-1 pt)
    completeness = signals.get("profile_completeness_score", 0)
    score += min(completeness / 100.0, 1.0)

    # 7. GitHub activity (0-2 pts) — JD values open-source
    github = signals.get("github_activity_score", -1)
    if github >= 50:
        score += 2.0
    elif github >= 20:
        score += 1.0

    # 8. Location / work mode compatibility (0-2 pts)
    country = candidate["profile"].get("country", "")
    location = normalize(candidate["profile"].get("location", ""))
    work_mode = signals.get("preferred_work_mode", "")

    if country == "India":
        target_cities = ["pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon", "gurugram"]
        if any(city in location for city in target_cities):
            score += 2.0
        elif signals.get("willing_to_relocate", False):
            score += 1.0
    elif signals.get("willing_to_relocate", False):
        score += 0.5

    return min(score, 20.0)


def generate_reasoning(candidate: dict, scores: dict) -> str:
    """Generate a concise reasoning string for the submission CSV."""
    c = candidate
    title = c["profile"]["current_title"]
    yoe = c["profile"]["years_of_experience"]

    # Count matched core skills
    matched = sum(
        1 for s in c.get("skills", [])
        if normalize(s["name"]) in CORE_SKILLS
    )

    resp_rate = c.get("redrob_signals", {}).get("recruiter_response_rate", 0)

    return (
        f"{title} with {yoe} yrs; "
        f"{matched} core skills matched; "
        f"response rate {resp_rate:.2f}; "
        f"title={scores['title']:.1f} skill={scores['skill']:.1f} "
        f"exp={scores['exp']:.1f} career={scores['career']:.1f} "
        f"behav={scores['behav']:.1f}"
    )


def score_candidate(candidate: dict) -> tuple:
    """Return (total_score, scores_dict) for a single candidate."""
    scores = {
        "title": title_score(candidate),
        "skill": skill_score(candidate),
        "exp": experience_score(candidate),
        "career": career_history_score(candidate),
        "behav": behavioral_score(candidate),
    }
    total = sum(scores.values())
    return total, scores


def load_candidates(path: str):
    """Load candidates from either .json or .jsonl file."""
    p = Path(path)
    candidates = []
    if p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    else:
        with open(p, "r", encoding="utf-8") as f:
            candidates = json.load(f)
    return candidates


def rank_candidates(input_path: str, output_path: str):
    """Main ranking pipeline."""
    print(f"[v1-heuristic] Loading candidates from {input_path}...")
    candidates = load_candidates(input_path)
    print(f"[v1-heuristic] Loaded {len(candidates)} candidates.")

    print("[v1-heuristic] Scoring candidates...")
    scored = []
    for c in candidates:
        total, scores = score_candidate(c)
        scored.append((c, total, scores))

    # Sort by total score descending, then by candidate_id ascending for ties
    scored.sort(key=lambda x: (-x[1], x[0]["candidate_id"]))

    # Take top 100
    top_100 = scored[:100]

    # Normalize scores to 0-1 range (max score = 100)
    max_raw = max(s[1] for s in top_100) if top_100 else 1.0
    min_raw = min(s[1] for s in top_100) if top_100 else 0.0
    score_range = max_raw - min_raw if max_raw != min_raw else 1.0

    print(f"[v1-heuristic] Writing top 100 to {output_path}...")
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (cand, raw_score, scores) in enumerate(top_100, start=1):
            # Normalize: rank 1 gets highest score, rank 100 gets lowest
            norm_score = round((raw_score - min_raw) / score_range, 4)
            reasoning = generate_reasoning(cand, scores)
            writer.writerow([cand["candidate_id"], rank, norm_score, reasoning])

    print(f"[v1-heuristic] Done. Top candidate: {top_100[0][0]['candidate_id']} "
          f"(raw={top_100[0][1]:.2f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rank_v1_heuristic.py <candidates_file> [output.csv]")
        print("  candidates_file: path to .json or .jsonl file")
        print("  output.csv: output path (default: submission_v1_heuristic.csv)")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "submission_v1_heuristic.csv"
    rank_candidates(input_file, output_file)
