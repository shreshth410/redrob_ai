#!/usr/bin/env python3
"""
Approach 3 — BM25 + Weighted Feature Hybrid Ranker
=====================================================
Combines BM25 text retrieval with structured feature scoring to create
a hybrid ranking system (the kind of approach the JD itself describes
as their current system, "BM25 + rule-based scoring").

Architecture:
  Stage 1: BM25 text retrieval — scores text similarity
  Stage 2: Structured feature scoring — 12 engineered features
  Stage 3: Weighted combination with learned-ish weights
  Stage 4: Behavioral penalty/boost

This is designed to be the strongest "no-ML-model" approach.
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

# ─── JD-Derived Requirements ────────────────────────────────────────────────

JD_QUERY = """
senior ai engineer machine learning embeddings retrieval ranking LLMs 
fine-tuning production deployment vector database Pinecone Weaviate Qdrant 
Milvus OpenSearch Elasticsearch FAISS Python sentence-transformers evaluation 
NDCG MRR A/B testing NLP search recommendation system hybrid retrieval 
product company startup LoRA QLoRA PEFT XGBoost learning-to-rank 
distributed systems inference optimization MLOps pipeline data engineering
ranking system recruiter candidate matching talent intelligence
"""

# Experience sweet spot from JD
IDEAL_YOE_MIN = 5.0
IDEAL_YOE_MAX = 9.0

# Core required skills (from "things you absolutely need")
MUST_HAVE_SKILLS = {
    "python", "embeddings", "sentence-transformers", "semantic search",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "vector database",
    "nlp", "ranking", "information retrieval",
}

# Nice-to-have skills (from "things we'd like")
NICE_TO_HAVE_SKILLS = {
    "fine-tuning llms", "lora", "qlora", "peft",
    "xgboost", "lightgbm", "learning-to-rank",
    "docker", "kubernetes", "distributed systems",
    "pytorch", "tensorflow", "huggingface", "transformers",
    "deep learning", "machine learning", "neural networks",
    "mlflow", "mlops", "wandb", "weights & biases",
    "aws", "gcp", "azure", "spark", "airflow", "kafka",
    "rag", "retrieval augmented generation",
    "gans", "image classification", "computer vision",
    "statistical modeling", "feature engineering",
    "fastapi", "flask", "django",
}

# Title relevance tiers
TITLE_TIERS = {
    "tier1": [  # direct match
        "ai engineer", "ml engineer", "machine learning engineer",
        "senior ai engineer", "senior ml engineer",
        "senior machine learning engineer", "applied scientist",
        "research engineer", "nlp engineer", "deep learning engineer",
        "search engineer", "ranking engineer",
    ],
    "tier2": [  # adjacent technical
        "data scientist", "senior data scientist", "software engineer",
        "backend engineer", "data engineer", "platform engineer",
        "analytics engineer", "infrastructure engineer",
        "junior ml engineer", "junior data scientist",
    ],
    "tier3": [  # weak signal
        "full stack engineer", "devops engineer", "sre",
        "product manager", "tech lead",
    ],
}

CONSULTING_COS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis",
}


# ─── BM25 Implementation ────────────────────────────────────────────────────

def tokenize(text: str) -> list:
    """Tokenize text for BM25."""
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
    """Okapi BM25 implementation."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_lens = []
        self.avg_dl = 0
        self.doc_freqs = Counter()
        self.n_docs = 0
        self.corpus = []

    def fit(self, corpus: list):
        """Fit on a list of token-lists."""
        self.corpus = corpus
        self.n_docs = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avg_dl = sum(self.doc_lens) / self.n_docs if self.n_docs else 1

        for doc in corpus:
            seen = set(doc)
            for token in seen:
                self.doc_freqs[token] += 1

    def score(self, query_tokens: list, doc_idx: int) -> float:
        """BM25 score for a query against document at doc_idx."""
        doc = self.corpus[doc_idx]
        doc_len = self.doc_lens[doc_idx]
        tf = Counter(doc)
        score = 0.0

        for q_term in query_tokens:
            if q_term not in tf:
                continue
            freq = tf[q_term]
            df = self.doc_freqs.get(q_term, 0)

            # IDF component
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

            # TF component with length normalization
            tf_norm = (freq * (self.k1 + 1)) / (
                freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_dl)
            )

            score += idf * tf_norm

        return score

    def score_all(self, query_tokens: list) -> list:
        """Score all documents against a query. Returns list of scores."""
        return [self.score(query_tokens, i) for i in range(self.n_docs)]


# ─── Feature Engineering ────────────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    """Build searchable text from candidate profile."""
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


def compute_features(candidate: dict) -> dict:
    """
    Extract 12 engineered features from structured data.
    Each feature is normalized to roughly 0-1 range.
    """
    p = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])

    features = {}

    # F1: Title relevance (0, 0.3, 0.7, 1.0)
    title = p.get("current_title", "").lower()
    if any(t in title for t in TITLE_TIERS["tier1"]):
        features["title_relevance"] = 1.0
    elif any(t in title for t in TITLE_TIERS["tier2"]):
        features["title_relevance"] = 0.6
    elif any(t in title for t in TITLE_TIERS["tier3"]):
        features["title_relevance"] = 0.3
    else:
        features["title_relevance"] = 0.05

    # F2: Experience band match (0-1)
    yoe = p.get("years_of_experience", 0)
    if IDEAL_YOE_MIN <= yoe <= IDEAL_YOE_MAX:
        features["exp_match"] = 1.0
    else:
        dist = min(abs(yoe - IDEAL_YOE_MIN), abs(yoe - IDEAL_YOE_MAX))
        features["exp_match"] = max(1.0 - dist * 0.15, 0.0)

    # F3: Must-have skill coverage (0-1)
    skill_names = {s["name"].lower() for s in skills}
    must_matches = len(skill_names & MUST_HAVE_SKILLS)
    features["must_have_coverage"] = min(must_matches / 5.0, 1.0)

    # F4: Nice-to-have skill coverage (0-1)
    nice_matches = len(skill_names & NICE_TO_HAVE_SKILLS)
    features["nice_to_have_coverage"] = min(nice_matches / 8.0, 1.0)

    # F5: Skill trust score — avg (endorsements × duration) for matched skills
    trust_scores = []
    for s in skills:
        if s["name"].lower() in (MUST_HAVE_SKILLS | NICE_TO_HAVE_SKILLS):
            endorse = min(s.get("endorsements", 0) / 30.0, 1.0)
            duration = min(s.get("duration_months", 0) / 36.0, 1.0)
            trust_scores.append((endorse + duration) / 2.0)
    features["skill_trust"] = (sum(trust_scores) / len(trust_scores)) if trust_scores else 0.0

    # F6: Career quality — product vs consulting company ratio
    if history:
        product_jobs = sum(1 for j in history if j.get("company", "").lower() not in CONSULTING_COS)
        features["career_quality"] = product_jobs / len(history)
    else:
        features["career_quality"] = 0.0

    # F7: Career descriptions contain production/deployment keywords
    prod_keywords = [
        "production", "deployed", "shipped", "scale", "real users",
        "pipeline", "ranking", "recommendation", "search", "retrieval",
        "embedding", "inference", "ml model", "a/b test",
    ]
    desc_text = " ".join(j.get("description", "").lower() for j in history)
    prod_hits = sum(1 for kw in prod_keywords if kw in desc_text)
    features["production_experience"] = min(prod_hits / 5.0, 1.0)

    # F8: Recruiter response rate
    features["response_rate"] = signals.get("recruiter_response_rate", 0)

    # F9: Activity recency (0-1)
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days = (TODAY - la).days
            features["recency"] = max(1.0 - days / 180.0, 0.0)
        except ValueError:
            features["recency"] = 0.0
    else:
        features["recency"] = 0.0

    # F10: GitHub activity (normalized, -1 → 0)
    github = signals.get("github_activity_score", -1)
    features["github"] = max(github, 0) / 100.0

    # F11: Location compatibility
    country = p.get("country", "")
    location = p.get("location", "").lower()
    target_cities = ["pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon", "gurugram"]
    if country == "India" and any(c in location for c in target_cities):
        features["location"] = 1.0
    elif country == "India":
        features["location"] = 0.6 if signals.get("willing_to_relocate", False) else 0.4
    elif signals.get("willing_to_relocate", False):
        features["location"] = 0.3
    else:
        features["location"] = 0.1

    # F12: Notice period compatibility
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        features["notice"] = 1.0
    elif notice <= 60:
        features["notice"] = 0.7
    elif notice <= 90:
        features["notice"] = 0.4
    else:
        features["notice"] = 0.1

    return features


# ─── Feature weights (hand-tuned) ───────────────────────────────────────────

FEATURE_WEIGHTS = {
    "title_relevance": 0.20,
    "exp_match": 0.08,
    "must_have_coverage": 0.12,
    "nice_to_have_coverage": 0.05,
    "skill_trust": 0.08,
    "career_quality": 0.07,
    "production_experience": 0.10,
    "response_rate": 0.08,
    "recency": 0.06,
    "github": 0.04,
    "location": 0.06,
    "notice": 0.06,
}

BM25_WEIGHT = 0.35
FEATURE_WEIGHT = 0.65


# ─── Main pipeline ───────────────────────────────────────────────────────────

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
    """Hybrid BM25 + feature ranking pipeline."""
    print(f"[v3-hybrid] Loading candidates from {input_path}...")
    candidates = load_candidates(input_path)
    print(f"[v3-hybrid] Loaded {len(candidates)} candidates.")

    # Stage 1: BM25 text retrieval
    print("[v3-hybrid] Building BM25 index...")
    corpus = [tokenize(build_candidate_text(c)) for c in candidates]
    bm25 = BM25(k1=1.5, b=0.75)
    bm25.fit(corpus)

    query_tokens = tokenize(JD_QUERY)
    print("[v3-hybrid] Computing BM25 scores...")
    bm25_scores = bm25.score_all(query_tokens)

    # Normalize BM25 scores to 0-1
    max_bm25 = max(bm25_scores) if bm25_scores else 1.0
    if max_bm25 > 0:
        bm25_scores = [s / max_bm25 for s in bm25_scores]

    # Stage 2: Feature scoring
    print("[v3-hybrid] Computing feature scores...")
    feature_scores = []
    all_features = []
    for c in candidates:
        feats = compute_features(c)
        all_features.append(feats)
        weighted_sum = sum(feats.get(k, 0) * w for k, w in FEATURE_WEIGHTS.items())
        feature_scores.append(weighted_sum)

    # Normalize feature scores to 0-1
    max_feat = max(feature_scores) if feature_scores else 1.0
    if max_feat > 0:
        feature_scores = [s / max_feat for s in feature_scores]

    # Stage 3: Combine
    print("[v3-hybrid] Combining scores...")
    scored = []
    for i, c in enumerate(candidates):
        combined = BM25_WEIGHT * bm25_scores[i] + FEATURE_WEIGHT * feature_scores[i]
        scored.append((c, combined, bm25_scores[i], feature_scores[i], all_features[i]))

    # Sort
    scored.sort(key=lambda x: (-x[1], x[0]["candidate_id"]))

    # Top 100
    top_100 = scored[:100]

    max_score = top_100[0][1] if top_100 else 1.0
    min_score = top_100[-1][1] if top_100 else 0.0
    score_range = max_score - min_score if max_score != min_score else 1.0

    print(f"[v3-hybrid] Writing top 100 to {output_path}...")
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (cand, combined, bm25_s, feat_s, feats) in enumerate(top_100, start=1):
            norm = round((combined - min_score) / score_range, 4)
            title = cand["profile"]["current_title"]
            yoe = cand["profile"]["years_of_experience"]
            rr = cand.get("redrob_signals", {}).get("recruiter_response_rate", 0)
            reasoning = (
                f"{title} with {yoe} yrs; "
                f"BM25={bm25_s:.3f} feat={feat_s:.3f}; "
                f"title_rel={feats.get('title_relevance', 0):.1f} "
                f"prod_exp={feats.get('production_experience', 0):.1f}; "
                f"response rate {rr:.2f}"
            )
            writer.writerow([cand["candidate_id"], rank, norm, reasoning])

    print(f"[v3-hybrid] Done. Top candidate: {top_100[0][0]['candidate_id']} "
          f"(combined={top_100[0][1]:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rank_v3_bm25_hybrid.py <candidates_file> [output.csv]")
        print("  candidates_file: path to .json or .jsonl file")
        print("  output.csv: output path (default: submission_v3_hybrid.csv)")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "submission_v3_hybrid.csv"
    rank_candidates(input_file, output_file)
