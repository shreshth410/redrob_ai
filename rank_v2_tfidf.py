#!/usr/bin/env python3
"""
Approach 2 — TF-IDF Text Similarity Ranker
============================================
Uses scikit-learn's TF-IDF vectorizer to compute cosine similarity between
the job description and each candidate's concatenated profile text.

Also incorporates a behavioral multiplier so pure text-match doesn't dominate.

Pipeline:
  1. Build a rich text representation for each candidate
  2. Compute TF-IDF vectors for candidates + JD
  3. Calculate cosine similarity (candidate vs JD)
  4. Apply behavioral multiplier
  5. Output top 100
"""

import csv
import json
import sys
import re
import math
from pathlib import Path
from datetime import datetime, date
from collections import Counter

# ─── JD Text (extracted from job_description.docx) ──────────────────────────

JOB_DESCRIPTION_TEXT = """
Senior AI Engineer - Founding Team at Redrob AI, Series A AI-native talent 
intelligence platform. Location: Pune/Noida India Hybrid.

Experience Required: 5-9 years.

We need someone simultaneously comfortable with deep technical depth in modern 
ML systems — embeddings, retrieval, ranking, LLMs, fine-tuning — and a scrappy 
product-engineering attitude willing to ship working systems quickly.

Own the intelligence layer of Redrob's product. That means the ranking, retrieval, 
and matching systems that decide what recruiters see when they search for candidates 
and what candidates see when they search for roles.

Things you absolutely need:
- Production experience with embeddings-based retrieval systems (sentence-transformers, 
  OpenAI embeddings, BGE, E5) deployed to real users. Handling embedding drift, 
  index refresh, retrieval-quality regression in production.
- Production experience with vector databases or hybrid search infrastructure — 
  Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS.
- Strong Python. Code quality matters.
- Hands-on experience designing evaluation frameworks for ranking systems — 
  NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation.

Things we'd like you to have:
- LLM fine-tuning experience (LoRA, QLoRA, PEFT)
- Experience with learning-to-rank models (XGBoost-based or neural)
- Prior exposure to HR-tech, recruiting tech, or marketplace products
- Background in distributed systems or large-scale inference optimization
- Open-source contributions in the AI/ML space

Ideal candidate: 6-8 years total experience, 4-5 in applied ML/AI roles at 
product companies. Has shipped at least one end-to-end ranking, search, or 
recommendation system to real users at meaningful scale. Strong opinions about 
retrieval (hybrid vs dense), evaluation (offline vs online), and LLM integration. 
Located in or willing to relocate to Noida or Pune.

Red flags: Title-chasers, framework enthusiasts, only consulting company experience 
(TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini), primarily computer vision/
speech/robotics without NLP/IR exposure, purely research without production deployment.
"""

TODAY = date.today()


# ─── TF-IDF Implementation (no external dependencies) ───────────────────────

def tokenize(text: str) -> list:
    """Simple tokenizer: lowercase, remove punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s\-+#]', ' ', text)
    tokens = text.split()
    # Remove very short tokens and stopwords
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
        'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'shall', 'can', 'this', 'that',
        'these', 'those', 'i', 'we', 'you', 'he', 'she', 'it', 'they', 'my',
        'our', 'your', 'his', 'her', 'its', 'their', 'what', 'which', 'who',
        'when', 'where', 'how', 'not', 'no', 'nor', 'if', 'then', 'than',
        'so', 'as', 'just', 'also', 'more', 'most', 'very', 'too', 'about',
    }
    return [t for t in tokens if len(t) >= 2 and t not in stopwords]


class SimpleTFIDF:
    """Minimal TF-IDF implementation — no scikit-learn dependency needed."""

    def __init__(self):
        self.vocab = {}
        self.idf = {}
        self.doc_count = 0

    def fit(self, documents: list):
        """Build vocabulary and IDF from a list of token-lists."""
        self.doc_count = len(documents)
        df = Counter()  # document frequency

        for doc_tokens in documents:
            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                df[token] += 1

        # Build vocab (only tokens appearing in at least 2 docs, or in JD)
        idx = 0
        for token, count in df.items():
            self.vocab[token] = idx
            self.idf[token] = math.log((self.doc_count + 1) / (count + 1)) + 1
            idx += 1

    def transform(self, doc_tokens: list) -> dict:
        """Convert a token list to a sparse TF-IDF vector (dict)."""
        tf = Counter(doc_tokens)
        total = len(doc_tokens) if doc_tokens else 1
        vector = {}
        for token, count in tf.items():
            if token in self.vocab:
                tfidf = (count / total) * self.idf.get(token, 1.0)
                vector[self.vocab[token]] = tfidf
        return vector

    @staticmethod
    def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
        """Cosine similarity between two sparse vectors."""
        if not vec_a or not vec_b:
            return 0.0

        # Dot product
        dot = sum(vec_a.get(k, 0) * vec_b.get(k, 0) for k in set(vec_a) & set(vec_b))

        # Magnitudes
        mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
        mag_b = math.sqrt(sum(v * v for v in vec_b.values()))

        if mag_a == 0 or mag_b == 0:
            return 0.0

        return dot / (mag_a * mag_b)


# ─── Candidate text builder ─────────────────────────────────────────────────

def build_candidate_text(candidate: dict) -> str:
    """
    Concatenate all relevant text fields into a single document.
    Repeat important fields (headline, current_title) for emphasis.
    """
    parts = []
    profile = candidate.get("profile", {})

    # Headline and title (repeated for emphasis)
    parts.append(profile.get("headline", "") + " " + profile.get("headline", ""))
    parts.append(profile.get("current_title", "") + " " + profile.get("current_title", ""))
    parts.append(profile.get("summary", ""))
    parts.append(profile.get("current_industry", ""))

    # Career history — descriptions are rich text
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
        parts.append(job.get("industry", ""))

    # Skills — names repeated based on proficiency level
    proficiency_weight = {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}
    for s in candidate.get("skills", []):
        name = s.get("name", "")
        weight = proficiency_weight.get(s.get("proficiency", "beginner"), 1)
        parts.append((name + " ") * weight)

    # Education
    for edu in candidate.get("education", []):
        parts.append(edu.get("field_of_study", ""))
        parts.append(edu.get("degree", ""))

    # Certifications
    for cert in candidate.get("certifications", []):
        parts.append(cert.get("name", ""))

    return " ".join(parts)


# ─── Behavioral multiplier ──────────────────────────────────────────────────

def behavioral_multiplier(candidate: dict) -> float:
    """
    Returns a multiplier between 0.3 and 1.2 based on behavioral signals.
    A completely inactive / unresponsive candidate gets heavily penalized.
    """
    signals = candidate.get("redrob_signals", {})
    mult = 1.0

    # Response rate: 0 → 0.5x, 1.0 → 1.1x
    rr = signals.get("recruiter_response_rate", 0)
    mult *= (0.5 + 0.6 * rr)

    # Activity recency
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days = (TODAY - la).days
            if days > 180:
                mult *= 0.6
            elif days > 90:
                mult *= 0.8
            elif days > 30:
                mult *= 0.9
        except ValueError:
            mult *= 0.7

    # Open to work
    if not signals.get("open_to_work_flag", False):
        mult *= 0.85

    # Interview completion
    icr = signals.get("interview_completion_rate", 0.5)
    if icr < 0.3:
        mult *= 0.7

    return max(mult, 0.3)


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
    """Main TF-IDF ranking pipeline."""
    print(f"[v2-tfidf] Loading candidates from {input_path}...")
    candidates = load_candidates(input_path)
    print(f"[v2-tfidf] Loaded {len(candidates)} candidates.")

    # Build text representations
    print("[v2-tfidf] Building text representations...")
    jd_tokens = tokenize(JOB_DESCRIPTION_TEXT)
    candidate_texts = []
    candidate_token_lists = []
    for c in candidates:
        text = build_candidate_text(c)
        tokens = tokenize(text)
        candidate_texts.append(text)
        candidate_token_lists.append(tokens)

    # Fit TF-IDF on all documents (JD + all candidates)
    print("[v2-tfidf] Fitting TF-IDF model...")
    all_docs = [jd_tokens] + candidate_token_lists
    tfidf = SimpleTFIDF()
    tfidf.fit(all_docs)

    # Transform JD
    jd_vec = tfidf.transform(jd_tokens)

    # Score each candidate
    print("[v2-tfidf] Computing cosine similarities...")
    scored = []
    for i, c in enumerate(candidates):
        cand_vec = tfidf.transform(candidate_token_lists[i])
        sim = SimpleTFIDF.cosine_similarity(jd_vec, cand_vec)

        # Apply behavioral multiplier
        bm = behavioral_multiplier(c)
        final_score = sim * bm

        scored.append((c, final_score, sim, bm))

    # Sort by final score descending, then candidate_id for ties
    scored.sort(key=lambda x: (-x[1], x[0]["candidate_id"]))

    # Top 100
    top_100 = scored[:100]

    # Normalize to 0-1
    max_score = top_100[0][1] if top_100 else 1.0
    min_score = top_100[-1][1] if top_100 else 0.0
    score_range = max_score - min_score if max_score != min_score else 1.0

    print(f"[v2-tfidf] Writing top 100 to {output_path}...")
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (cand, final, sim, bm) in enumerate(top_100, start=1):
            norm = round((final - min_score) / score_range, 4)
            title = cand["profile"]["current_title"]
            yoe = cand["profile"]["years_of_experience"]
            rr = cand.get("redrob_signals", {}).get("recruiter_response_rate", 0)
            reasoning = (
                f"{title} with {yoe} yrs; "
                f"TF-IDF sim={sim:.3f}; behavioral mult={bm:.2f}; "
                f"response rate {rr:.2f}"
            )
            writer.writerow([cand["candidate_id"], rank, norm, reasoning])

    print(f"[v2-tfidf] Done. Top candidate: {top_100[0][0]['candidate_id']} "
          f"(sim={top_100[0][2]:.4f}, final={top_100[0][1]:.4f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rank_v2_tfidf.py <candidates_file> [output.csv]")
        print("  candidates_file: path to .json or .jsonl file")
        print("  output.csv: output path (default: submission_v2_tfidf.csv)")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "submission_v2_tfidf.csv"
    rank_candidates(input_file, output_file)
