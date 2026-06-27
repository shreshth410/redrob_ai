#!/usr/bin/env python3
"""
Approach 4 — Two-Stage Retrieval + Re-Ranking Pipeline
========================================================
Mimics how modern production search systems work:

  Stage 1 (Retrieval): Fast BM25 + heuristic pre-filter to get top ~500
  Stage 2 (Re-ranking): Detailed multi-signal scoring with cross-feature
           interactions, anti-honeypot logic, and JD gap analysis

This approach is the most sophisticated and tries to address the JD's
explicit warning: "The right answer involves reasoning about the gap
between what the JD says and what the JD means."

Key innovations:
  - Anti-honeypot detection (skills that don't match career history)
  - Career trajectory analysis (not just current title)
  - JD gap reasoning (implicit requirements beyond keyword matching)
  - Cross-feature interactions (e.g. title × skill depth)
"""

import csv
import json
import sys
import re
import math
from pathlib import Path
from datetime import datetime, date
from collections import Counter

TODAY = date.today()

# ─── Constants ────────────────────────────────────────────────────────────────

JD_QUERY_TOKENS = """
senior ai engineer machine learning embeddings retrieval ranking llm
fine-tuning production deployment vector database pinecone weaviate qdrant
milvus opensearch elasticsearch faiss python pytorch tensorflow
sentence-transformers evaluation ndcg mrr nlp search recommendation
hybrid retrieval product company startup lora peft xgboost mlops
pipeline data engineering ranking system inference optimization
""".lower().split()

# Skills categorized by relevance tier
TIER1_SKILLS = {  # "things you absolutely need"
    "python", "embeddings", "sentence-transformers", "semantic search",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "vector database",
    "nlp", "ranking", "information retrieval",
    "deep learning", "machine learning", "neural networks",
    "pytorch", "tensorflow",
}

TIER2_SKILLS = {  # "things we'd like"
    "fine-tuning llms", "lora", "qlora", "peft",
    "xgboost", "lightgbm", "feature engineering",
    "docker", "kubernetes", "mlops", "mlflow",
    "wandb", "weights & biases", "bentoml",
    "transformers", "huggingface", "hugging face",
    "rag", "retrieval augmented generation",
    "aws", "gcp", "azure",
}

TIER3_SKILLS = {  # tangentially relevant
    "spark", "airflow", "kafka", "sql", "pandas", "numpy",
    "scikit-learn", "fastapi", "flask", "django",
    "statistical modeling", "computer vision",
    "image classification", "gans", "speech recognition", "tts",
    "apache beam", "data engineering",
}

ALL_AI_SKILLS = TIER1_SKILLS | TIER2_SKILLS | TIER3_SKILLS

# Non-AI skills that shouldn't be counted as AI expertise
NON_AI_SKILLS = {
    "photoshop", "illustrator", "figma", "marketing", "seo",
    "content writing", "project management", "excel", "powerpoint",
    "salesforce", "accounting", "tailwind", "react", "angular",
    "vue", "javascript", "typescript", "css", "html",
}

# Title classifications
AI_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "senior ml engineer", "data scientist",
    "senior data scientist", "applied scientist", "research engineer",
    "nlp engineer", "deep learning engineer", "search engineer",
    "senior machine learning engineer", "junior ml engineer",
}

TECH_TITLES = {
    "software engineer", "backend engineer", "data engineer",
    "full stack engineer", "platform engineer", "analytics engineer",
    "devops engineer", "infrastructure engineer", "junior data scientist",
}

NON_TECH_TITLES = {
    "hr manager", "marketing manager", "sales executive",
    "content writer", "graphic designer", "accountant",
    "operations manager", "customer support", "project manager",
    "civil engineer", "mechanical engineer", "business analyst",
}

CONSULTING_COS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis",
}


# ─── BM25 (reused from v3) ──────────────────────────────────────────────────

def tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\-+#.]', ' ', text)
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'this', 'that', 'these', 'those', 'i', 'we', 'you', 'it',
        'they', 'my', 'our', 'your', 'its', 'their', 'not', 'if', 'as',
    }
    return [t for t in text.split() if len(t) >= 2 and t not in stopwords]


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_lens = []
        self.avg_dl = 0
        self.doc_freqs = Counter()
        self.n_docs = 0
        self.corpus = []

    def fit(self, corpus):
        self.corpus = corpus
        self.n_docs = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avg_dl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1
        for doc in corpus:
            for token in set(doc):
                self.doc_freqs[token] += 1

    def score(self, query_tokens, doc_idx):
        doc = self.corpus[doc_idx]
        doc_len = self.doc_lens[doc_idx]
        tf = Counter(doc)
        score = 0.0
        for q_term in query_tokens:
            if q_term not in tf:
                continue
            freq = tf[q_term]
            df = self.doc_freqs.get(q_term, 0)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            tf_norm = (freq * (self.k1 + 1)) / (
                freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
            )
            score += idf * tf_norm
        return score


# ─── Anti-Honeypot Detection ────────────────────────────────────────────────

def detect_honeypot(candidate: dict) -> float:
    """
    Returns a penalty multiplier (0.0 - 1.0) based on honeypot signals.

    Honeypot indicators:
    1. Non-tech title but many AI skills listed
    2. Skills have low endorsements and short duration (keyword stuffing)
    3. Career descriptions don't mention anything technical
    4. Skill proficiency is "advanced"/"expert" but endorsements are 0
    """
    penalty = 1.0  # no penalty by default

    title = candidate["profile"].get("current_title", "").lower()
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])

    is_non_tech = any(t in title for t in NON_TECH_TITLES)
    ai_skill_count = sum(1 for s in skills if s["name"].lower() in ALL_AI_SKILLS)

    # Signal 1: Non-tech title with many AI skills = suspicious
    if is_non_tech and ai_skill_count >= 6:
        penalty *= 0.4  # heavy penalty

    # Signal 2: Many skills with 0 endorsements and short duration
    suspicious_skills = 0
    for s in skills:
        if s["name"].lower() in ALL_AI_SKILLS:
            if s.get("endorsements", 0) == 0 and s.get("duration_months", 0) < 6:
                suspicious_skills += 1
    if ai_skill_count > 0 and suspicious_skills / max(ai_skill_count, 1) > 0.5:
        penalty *= 0.6

    # Signal 3: Career descriptions are non-technical but skills are AI-heavy
    if history and ai_skill_count >= 5:
        desc_text = " ".join(j.get("description", "").lower() for j in history)
        tech_keywords = [
            "model", "algorithm", "data", "pipeline", "deploy", "code",
            "engineering", "ml", "ai", "machine learning", "neural",
            "python", "system", "architecture", "api", "database",
        ]
        tech_hits = sum(1 for kw in tech_keywords if kw in desc_text)
        if tech_hits < 3:
            penalty *= 0.5  # descriptions don't back up the skills

    # Signal 4: Self-reported "expert" with 0 endorsements
    expert_no_endorse = 0
    for s in skills:
        if s.get("proficiency") in ("expert", "advanced") and s.get("endorsements", 0) == 0:
            expert_no_endorse += 1
    if expert_no_endorse >= 3:
        penalty *= 0.7

    return penalty


# ─── Stage 2: Detailed Re-Ranking Scorer ────────────────────────────────────

def rerank_score(candidate: dict) -> tuple:
    """
    Detailed scoring with cross-feature interactions.
    Returns (score, reasoning_components).
    """
    p = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])

    components = {}

    # ─── 1. Title & Role Alignment (0-25) ────────────────────────────────
    title = p.get("current_title", "").lower()
    title_score = 0

    if any(t in title for t in AI_TITLES):
        title_score = 22
    elif any(t in title for t in TECH_TITLES):
        title_score = 12
    else:
        title_score = 2

    # Past title trajectory bonus
    past_ai_roles = sum(
        1 for j in history
        if any(t in j.get("title", "").lower() for t in AI_TITLES)
        and not j.get("is_current", False)
    )
    title_score += min(past_ai_roles * 1.5, 3)

    components["title"] = min(title_score, 25)

    # ─── 2. Skill Depth & Trust (0-20) ───────────────────────────────────
    skill_score = 0
    skill_names_lower = {s["name"].lower() for s in skills}

    # Tier 1 skill coverage (max 10 pts)
    t1_matches = skill_names_lower & TIER1_SKILLS
    skill_score += min(len(t1_matches) * 2.5, 10)

    # Tier 2 skill coverage (max 5 pts)
    t2_matches = skill_names_lower & TIER2_SKILLS
    skill_score += min(len(t2_matches) * 1.5, 5)

    # Skill trust: weighted average of endorsements × duration for matched skills
    trust_vals = []
    for s in skills:
        if s["name"].lower() in (TIER1_SKILLS | TIER2_SKILLS):
            e = min(s.get("endorsements", 0) / 25.0, 1.0)
            d = min(s.get("duration_months", 0) / 30.0, 1.0)
            trust_vals.append((e + d) / 2)

    avg_trust = (sum(trust_vals) / len(trust_vals)) if trust_vals else 0
    skill_score += avg_trust * 5  # max 5 pts

    # Assessment verification bonus
    assessments = signals.get("skill_assessment_scores", {})
    verified_high = sum(
        1 for name, score in assessments.items()
        if name.lower() in ALL_AI_SKILLS and score >= 70
    )
    skill_score += min(verified_high * 0.5, 2)

    components["skill"] = min(skill_score, 20)

    # ─── 3. Experience Fit (0-12) ────────────────────────────────────────
    yoe = p.get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        exp_score = 12
    elif 4 <= yoe < 5 or 9 < yoe <= 11:
        exp_score = 8
    elif 3 <= yoe < 4 or 11 < yoe <= 14:
        exp_score = 5
    else:
        exp_score = 2

    components["experience"] = exp_score

    # ─── 4. Career History Quality (0-18) ────────────────────────────────
    career_score = 0

    # Product vs consulting ratio
    if history:
        product_jobs = sum(
            1 for j in history
            if j.get("company", "").lower() not in CONSULTING_COS
        )
        ratio = product_jobs / len(history)
        career_score += ratio * 6  # max 6 pts

        # All consulting = big penalty (per JD)
        if product_jobs == 0 and len(history) >= 2:
            career_score -= 4

    # Production/deployment experience in descriptions
    prod_keywords = {
        "production": 2, "deployed": 2, "shipped": 2, "real users": 3,
        "scale": 1, "ranking system": 3, "recommendation": 2,
        "search system": 3, "retrieval": 2, "embedding": 2,
        "a/b test": 2, "ml model": 2, "pipeline": 1,
        "inference": 2, "evaluation": 1,
    }
    desc_text = " ".join(j.get("description", "").lower() for j in history)
    prod_score = sum(
        weight for kw, weight in prod_keywords.items() if kw in desc_text
    )
    career_score += min(prod_score, 8)  # max 8 pts

    # Career progression signal
    if len(history) >= 2:
        titles_in_order = [j.get("title", "").lower() for j in history]
        has_progression = any(
            any(t in title for t in AI_TITLES)
            for title in titles_in_order
        )
        if has_progression:
            career_score += 2

    components["career"] = max(min(career_score, 18), 0)

    # ─── 5. Behavioral & Availability (0-15) ────────────────────────────
    behav_score = 0

    # Response rate (0-4)
    rr = signals.get("recruiter_response_rate", 0)
    behav_score += rr * 4

    # Activity recency (0-3)
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days = (TODAY - la).days
            if days <= 14:
                behav_score += 3
            elif days <= 30:
                behav_score += 2.5
            elif days <= 60:
                behav_score += 1.5
            elif days <= 120:
                behav_score += 0.5
        except ValueError:
            pass

    # Open to work (0-1.5)
    if signals.get("open_to_work_flag", False):
        behav_score += 1.5

    # Interview completion (0-1.5)
    icr = signals.get("interview_completion_rate", 0)
    behav_score += icr * 1.5

    # Notice period (0-1.5)
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        behav_score += 1.5
    elif notice <= 60:
        behav_score += 0.8

    # GitHub (0-1.5)
    github = signals.get("github_activity_score", -1)
    if github >= 50:
        behav_score += 1.5
    elif github >= 20:
        behav_score += 0.8

    # Location (0-1.5)
    country = p.get("country", "")
    location = p.get("location", "").lower()
    target = ["pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon", "gurugram"]
    if country == "India" and any(c in location for c in target):
        behav_score += 1.5
    elif country == "India" and signals.get("willing_to_relocate", False):
        behav_score += 0.8
    elif country == "India":
        behav_score += 0.4

    components["behavioral"] = min(behav_score, 15)

    # ─── 6. Cross-Feature Interactions (0-10) ────────────────────────────
    interaction_score = 0

    # Title × Skill depth: AI title + strong skills = multiplicative bonus
    if components["title"] >= 20 and components["skill"] >= 15:
        interaction_score += 4

    # Career × Skill trust: production experience + trusted skills
    if components["career"] >= 12 and avg_trust >= 0.5:
        interaction_score += 3

    # Experience × Title: right experience band + right title
    if components["experience"] >= 10 and components["title"] >= 18:
        interaction_score += 3

    components["interaction"] = min(interaction_score, 10)

    # ─── Total + honeypot penalty ────────────────────────────────────────
    raw_total = sum(components.values())
    honeypot_mult = detect_honeypot(candidate)
    final_total = raw_total * honeypot_mult

    components["honeypot_mult"] = honeypot_mult
    components["raw_total"] = raw_total

    return final_total, components


# ─── Main Pipeline ───────────────────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    parts = []
    p = candidate.get("profile", {})
    parts.append(p.get("headline", ""))
    parts.append(p.get("summary", ""))
    parts.append(p.get("current_title", ""))
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    for s in candidate.get("skills", []):
        parts.append(s.get("name", ""))
    for edu in candidate.get("education", []):
        parts.append(edu.get("field_of_study", ""))
    for cert in candidate.get("certifications", []):
        parts.append(cert.get("name", ""))
    return " ".join(parts)


def load_candidates(path: str):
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
    """Two-stage retrieval + re-ranking pipeline."""
    print(f"[v4-rerank] Loading candidates from {input_path}...")
    candidates = load_candidates(input_path)
    n_total = len(candidates)
    print(f"[v4-rerank] Loaded {n_total} candidates.")

    # ─── Stage 1: Fast retrieval to get top N ────────────────────────────
    STAGE1_CUTOFF = min(500, n_total)  # re-rank top 500

    print(f"[v4-rerank] Stage 1: BM25 retrieval (selecting top {STAGE1_CUTOFF})...")
    corpus = [tokenize(build_candidate_text(c)) for c in candidates]
    bm25 = BM25(k1=1.5, b=0.75)
    bm25.fit(corpus)

    # Score all candidates with BM25
    bm25_scored = []
    for i in range(n_total):
        s = bm25.score(JD_QUERY_TOKENS, i)
        bm25_scored.append((i, s))

    # Sort and take top N
    bm25_scored.sort(key=lambda x: -x[1])
    stage1_indices = [idx for idx, _ in bm25_scored[:STAGE1_CUTOFF]]

    print(f"[v4-rerank] Stage 1 complete. BM25 score range: "
          f"{bm25_scored[0][1]:.2f} - {bm25_scored[STAGE1_CUTOFF-1][1]:.2f}")

    # ─── Stage 2: Detailed re-ranking ────────────────────────────────────
    print(f"[v4-rerank] Stage 2: Re-ranking {STAGE1_CUTOFF} candidates...")
    reranked = []
    for idx in stage1_indices:
        c = candidates[idx]
        final_score, components = rerank_score(c)

        # Blend with BM25 score (give some credit to text match)
        bm25_norm = bm25_scored[stage1_indices.index(idx) if idx in stage1_indices else 0][1]
        max_bm25 = bm25_scored[0][1] if bm25_scored[0][1] > 0 else 1.0
        bm25_contribution = (bm25_norm / max_bm25) * 10  # max 10 pts from BM25

        total = final_score + bm25_contribution
        reranked.append((c, total, components, bm25_contribution))

    # Sort by total score descending, tie-break by candidate_id
    reranked.sort(key=lambda x: (-x[1], x[0]["candidate_id"]))

    # Top 100
    top_100 = reranked[:100]

    max_score = top_100[0][1] if top_100 else 1.0
    min_score = top_100[-1][1] if top_100 else 0.0
    score_range = max_score - min_score if max_score != min_score else 1.0

    print(f"[v4-rerank] Writing top 100 to {output_path}...")
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (cand, total, comps, bm25_c) in enumerate(top_100, start=1):
            norm = round((total - min_score) / score_range, 4)
            title = cand["profile"]["current_title"]
            yoe = cand["profile"]["years_of_experience"]
            hp = comps.get("honeypot_mult", 1.0)
            rr = cand.get("redrob_signals", {}).get("recruiter_response_rate", 0)

            reasoning = (
                f"{title} with {yoe} yrs; "
                f"title={comps.get('title', 0):.0f} "
                f"skill={comps.get('skill', 0):.0f} "
                f"career={comps.get('career', 0):.0f} "
                f"behav={comps.get('behavioral', 0):.0f} "
                f"interact={comps.get('interaction', 0):.0f}; "
                f"honeypot={'CLEAN' if hp >= 0.9 else f'FLAGGED({hp:.1f})'}; "
                f"resp_rate={rr:.2f}"
            )
            writer.writerow([cand["candidate_id"], rank, norm, reasoning])

    print(f"[v4-rerank] Done. Top candidate: {top_100[0][0]['candidate_id']} "
          f"(total={top_100[0][1]:.2f}, honeypot={top_100[0][2].get('honeypot_mult', 1):.2f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rank_v4_rerank.py <candidates_file> [output.csv]")
        print("  candidates_file: path to .json or .jsonl file")
        print("  output.csv: output path (default: submission_v4_rerank.csv)")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "submission_v4_rerank.csv"
    rank_candidates(input_file, output_file)
