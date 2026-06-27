#!/usr/bin/env python3
"""
Evaluation & Comparison Suite for Ranking Submissions
======================================================
Since no ground-truth labels exist, this script evaluates ranking quality
using multiple proxy signals:

1. SANITY CHECKS — Do the top-ranked candidates actually match the JD?
   - What % have AI/ML titles vs non-tech titles?
   - What's the avg years of experience (should cluster around 5-9)?
   - What % are from consulting-only backgrounds?
   - What's the avg behavioral signal quality?

2. CROSS-RANKER AGREEMENT — How much do your 4 approaches agree?
   - Top-K overlap (Jaccard similarity)
   - Spearman rank correlation between rankers
   - Candidates that ALL rankers agree on = highest confidence picks

3. HONEYPOT DETECTION AUDIT — Inspect suspicious candidates that made it in
   - Non-tech title + many AI skills
   - Skills with no endorsements
   - Career descriptions that don't mention anything technical

4. DISTRIBUTION ANALYSIS — Score and feature distributions
   - Are scores well-spread or clustered?
   - Feature contribution breakdown

Usage:
  python evaluate.py <candidates_file> <csv1> [csv2] [csv3] [csv4]

  # Compare all 4 rankers:
  python evaluate.py sample_candidates.json submission_v1.csv submission_v2.csv submission_v3.csv submission_v4.csv

  # Evaluate a single ranker:
  python evaluate.py sample_candidates.json submission_v4.csv
"""

import csv
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, date

TODAY = date.today()

# ─── JD-Derived Constants ────────────────────────────────────────────────────

AI_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "senior ml engineer", "data scientist",
    "senior data scientist", "applied scientist", "research engineer",
    "nlp engineer", "deep learning engineer", "search engineer",
    "senior machine learning engineer", "junior ml engineer",
    "recommendation systems engineer",
}

TECH_TITLES = {
    "software engineer", "backend engineer", "data engineer",
    "full stack engineer", "platform engineer", "analytics engineer",
    "devops engineer", "infrastructure engineer", "cloud engineer",
    "junior data scientist", "frontend engineer",
}

NON_TECH_TITLES = {
    "hr manager", "marketing manager", "sales executive",
    "content writer", "graphic designer", "accountant",
    "operations manager", "customer support", "project manager",
    "civil engineer", "mechanical engineer", "business analyst",
}

AI_SKILLS = {
    "python", "pytorch", "tensorflow", "scikit-learn",
    "nlp", "deep learning", "machine learning", "neural networks",
    "embeddings", "sentence-transformers", "semantic search",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "vector database",
    "fine-tuning llms", "lora", "qlora", "peft",
    "xgboost", "lightgbm", "feature engineering",
    "transformers", "huggingface", "hugging face",
    "rag", "retrieval augmented generation",
    "ranking", "information retrieval", "recommendation systems",
    "gans", "image classification", "computer vision",
    "speech recognition", "tts", "statistical modeling",
    "mlflow", "mlops", "wandb", "weights & biases", "bentoml",
    "docker", "kubernetes", "spark", "airflow", "kafka",
    "aws", "gcp", "azure",
}

CONSULTING_COS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "mphasis",
}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_candidates(path: str) -> dict:
    """Load candidates and index by candidate_id."""
    p = Path(path)
    candidates = {}
    if p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    c = json.loads(line)
                    candidates[c["candidate_id"]] = c
    else:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            for c in data:
                candidates[c["candidate_id"]] = c
    return candidates


def load_submission(csv_path: str) -> list:
    """Load submission CSV. Returns list of (candidate_id, rank, score, reasoning)."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "candidate_id": row["candidate_id"],
                "rank": int(row["rank"]),
                "score": float(row["score"]),
                "reasoning": row.get("reasoning", ""),
            })
    return sorted(rows, key=lambda x: x["rank"])


def classify_title(title: str) -> str:
    """Classify a title as AI, TECH, NON_TECH, or UNKNOWN."""
    t = title.lower().strip()
    if any(ai in t for ai in AI_TITLES):
        return "AI/ML"
    elif any(tech in t for tech in TECH_TITLES):
        return "TECH"
    elif any(nt in t for nt in NON_TECH_TITLES):
        return "NON_TECH"
    return "UNKNOWN"


def count_ai_skills(candidate: dict) -> int:
    """Count how many AI-relevant skills a candidate has."""
    return sum(
        1 for s in candidate.get("skills", [])
        if s["name"].lower() in AI_SKILLS
    )


def is_honeypot_suspect(candidate: dict) -> dict:
    """Check if a candidate looks like a honeypot. Returns dict of flags."""
    flags = {}
    title = candidate["profile"].get("current_title", "").lower()
    skills = candidate.get("skills", [])
    history = candidate.get("career_history", [])

    title_class = classify_title(title)
    ai_skill_count = count_ai_skills(candidate)

    # Flag 1: Non-tech title + many AI skills
    if title_class == "NON_TECH" and ai_skill_count >= 5:
        flags["title_skill_mismatch"] = f"{title} has {ai_skill_count} AI skills"

    # Flag 2: Skills with 0 endorsements
    zero_endorse = [
        s["name"] for s in skills
        if s["name"].lower() in AI_SKILLS and s.get("endorsements", 0) == 0
    ]
    if len(zero_endorse) >= 3:
        flags["zero_endorsement_skills"] = zero_endorse

    # Flag 3: Career descriptions don't match skills
    desc_text = " ".join(j.get("description", "").lower() for j in history)
    tech_kw_in_desc = sum(1 for kw in [
        "model", "algorithm", "ml", "ai", "machine learning", "neural",
        "data", "pipeline", "deploy", "python", "engineering",
    ] if kw in desc_text)
    if ai_skill_count >= 5 and tech_kw_in_desc < 3:
        flags["career_doesnt_match_skills"] = (
            f"{ai_skill_count} AI skills but only {tech_kw_in_desc} tech keywords in career descriptions"
        )

    # Flag 4: All consulting companies
    if history:
        all_consulting = all(
            j.get("company", "").lower() in CONSULTING_COS
            for j in history
        )
        if all_consulting and len(history) >= 2:
            flags["all_consulting"] = [j.get("company", "") for j in history]

    return flags


# ─── Evaluation Functions ────────────────────────────────────────────────────

def sanity_check(submission: list, candidates: dict, label: str):
    """Run sanity checks on a single submission."""
    print(f"\n{'='*70}")
    print(f"  SANITY CHECK: {label}")
    print(f"  ({len(submission)} candidates ranked)")
    print(f"{'='*70}")

    # Classify titles
    title_classes = Counter()
    yoe_list = []
    response_rates = []
    github_scores = []
    notice_periods = []
    active_days = []
    location_india = 0
    open_to_work = 0
    honeypot_suspects = []

    for row in submission:
        cid = row["candidate_id"]
        if cid not in candidates:
            print(f"  ⚠ WARNING: {cid} not found in candidate data!")
            continue

        c = candidates[cid]
        p = c["profile"]
        signals = c.get("redrob_signals", {})

        # Title
        title_class = classify_title(p.get("current_title", ""))
        title_classes[title_class] += 1

        # Experience
        yoe_list.append(p.get("years_of_experience", 0))

        # Behavioral
        response_rates.append(signals.get("recruiter_response_rate", 0))
        github_scores.append(max(signals.get("github_activity_score", -1), 0))

        notice = signals.get("notice_period_days", 90)
        notice_periods.append(notice)

        last_active = signals.get("last_active_date", "")
        if last_active:
            try:
                la = datetime.strptime(last_active, "%Y-%m-%d").date()
                active_days.append((TODAY - la).days)
            except ValueError:
                pass

        if p.get("country", "") == "India":
            location_india += 1

        if signals.get("open_to_work_flag", False):
            open_to_work += 1

        # Honeypot check
        flags = is_honeypot_suspect(c)
        if flags:
            honeypot_suspects.append((row["rank"], cid, p.get("current_title", ""), flags))

    n = len(submission)

    # ─── Title Distribution ───
    print(f"\n  📋 TITLE DISTRIBUTION:")
    for cls in ["AI/ML", "TECH", "NON_TECH", "UNKNOWN"]:
        count = title_classes.get(cls, 0)
        pct = count / n * 100 if n else 0
        bar = "█" * int(pct / 2)
        quality = ""
        if cls == "AI/ML":
            quality = "✅ GOOD" if pct > 30 else "⚠ LOW" if pct > 10 else "❌ VERY LOW"
        elif cls == "NON_TECH":
            quality = "✅ GOOD" if pct < 20 else "⚠ HIGH" if pct < 40 else "❌ VERY HIGH"
        print(f"    {cls:10s}: {count:3d} ({pct:5.1f}%) {bar} {quality}")

    # ─── Experience Distribution ───
    if yoe_list:
        avg_yoe = sum(yoe_list) / len(yoe_list)
        in_band = sum(1 for y in yoe_list if 5 <= y <= 9)
        in_band_pct = in_band / len(yoe_list) * 100
        print(f"\n  📊 EXPERIENCE:")
        print(f"    Average: {avg_yoe:.1f} years (ideal: 5-9)")
        print(f"    In ideal band (5-9 yrs): {in_band} ({in_band_pct:.0f}%) "
              f"{'✅' if in_band_pct > 40 else '⚠' if in_band_pct > 20 else '❌'}")
        print(f"    Range: {min(yoe_list):.1f} - {max(yoe_list):.1f} years")

        # Histogram
        bins = [(0, 3, "<3"), (3, 5, "3-5"), (5, 7, "5-7"),
                (7, 9, "7-9"), (9, 12, "9-12"), (12, 50, "12+")]
        print(f"    Distribution:")
        for lo, hi, label in bins:
            count = sum(1 for y in yoe_list if lo <= y < hi)
            bar = "█" * count
            print(f"      {label:5s}: {count:3d} {bar}")

    # ─── Behavioral Signals ───
    print(f"\n  📡 BEHAVIORAL SIGNALS:")
    if response_rates:
        avg_rr = sum(response_rates) / len(response_rates)
        high_rr = sum(1 for r in response_rates if r >= 0.5)
        low_rr = sum(1 for r in response_rates if r < 0.2)
        print(f"    Avg response rate: {avg_rr:.2f} "
              f"{'✅' if avg_rr > 0.4 else '⚠' if avg_rr > 0.2 else '❌'}")
        print(f"    High responders (≥50%): {high_rr}/{n}")
        print(f"    Low responders (<20%): {low_rr}/{n} "
              f"{'✅' if low_rr < n*0.3 else '⚠' if low_rr < n*0.5 else '❌'}")

    if active_days:
        avg_days = sum(active_days) / len(active_days)
        recent = sum(1 for d in active_days if d <= 30)
        stale = sum(1 for d in active_days if d > 180)
        print(f"    Avg days since last active: {avg_days:.0f} "
              f"{'✅' if avg_days < 60 else '⚠' if avg_days < 120 else '❌'}")
        print(f"    Active in last 30 days: {recent}/{n}")
        print(f"    Stale (>180 days): {stale}/{n} "
              f"{'✅' if stale < n*0.1 else '⚠' if stale < n*0.3 else '❌'}")

    if notice_periods:
        sub30 = sum(1 for np_ in notice_periods if np_ <= 30)
        sub60 = sum(1 for np_ in notice_periods if np_ <= 60)
        print(f"    Notice ≤30 days: {sub30}/{n} (JD prefers sub-30)")
        print(f"    Notice ≤60 days: {sub60}/{n}")

    print(f"\n  📍 LOCATION & AVAILABILITY:")
    print(f"    India-based: {location_india}/{n}")
    print(f"    Open to work: {open_to_work}/{n} "
          f"{'✅' if open_to_work/n > 0.6 else '⚠'}")

    if github_scores:
        avg_gh = sum(github_scores) / len(github_scores)
        active_gh = sum(1 for g in github_scores if g >= 20)
        print(f"    Avg GitHub score: {avg_gh:.1f}/100")
        print(f"    Active GitHub (≥20): {active_gh}/{n}")

    # ─── Honeypot Suspects ───
    if honeypot_suspects:
        print(f"\n  🍯 HONEYPOT SUSPECTS ({len(honeypot_suspects)} flagged):")
        for rank, cid, title, flags in honeypot_suspects[:10]:
            print(f"    Rank {rank:3d}: {cid} ({title})")
            for flag_name, flag_detail in flags.items():
                print(f"             ⚠ {flag_name}: {flag_detail}")
    else:
        print(f"\n  🍯 HONEYPOT SUSPECTS: None detected ✅")

    # ─── Score Distribution ───
    scores = [r["score"] for r in submission]
    if scores:
        avg_score = sum(scores) / len(scores)
        print(f"\n  📈 SCORE DISTRIBUTION:")
        print(f"    Range: {min(scores):.4f} - {max(scores):.4f}")
        print(f"    Average: {avg_score:.4f}")

        # Check if scores are well-spread
        spread = max(scores) - min(scores)
        print(f"    Spread: {spread:.4f} "
              f"{'✅ Good spread' if spread > 0.5 else '⚠ Narrow spread'}")


def compare_rankers(submissions: dict):
    """Compare multiple ranker outputs."""
    if len(submissions) < 2:
        return

    names = list(submissions.keys())

    print(f"\n{'='*70}")
    print(f"  CROSS-RANKER COMPARISON ({len(names)} rankers)")
    print(f"{'='*70}")

    # Build rank maps: candidate_id → rank
    rank_maps = {}
    id_sets = {}
    for name, sub in submissions.items():
        rank_maps[name] = {r["candidate_id"]: r["rank"] for r in sub}
        id_sets[name] = set(r["candidate_id"] for r in sub)

    # ─── Top-K Overlap (Jaccard) ───
    for k in [10, 25, 50]:
        print(f"\n  🔀 TOP-{k} OVERLAP (Jaccard Similarity):")
        top_k_sets = {}
        for name, sub in submissions.items():
            top_k_sets[name] = set(
                r["candidate_id"] for r in sub if r["rank"] <= k
            )

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = top_k_sets[names[i]], top_k_sets[names[j]]
                if a or b:
                    jaccard = len(a & b) / len(a | b)
                    overlap = len(a & b)
                    quality = "✅" if jaccard > 0.5 else "⚠" if jaccard > 0.2 else "❌"
                    print(f"    {names[i]:15s} vs {names[j]:15s}: "
                          f"{overlap}/{k} overlap, Jaccard={jaccard:.3f} {quality}")

    # ─── Spearman Rank Correlation ───
    print(f"\n  📊 SPEARMAN RANK CORRELATION:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = id_sets[names[i]] & id_sets[names[j]]
            if len(common) < 3:
                print(f"    {names[i]:15s} vs {names[j]:15s}: "
                      f"Too few common candidates ({len(common)})")
                continue

            # Compute Spearman's rho
            ranks_a = [rank_maps[names[i]][cid] for cid in common]
            ranks_b = [rank_maps[names[j]][cid] for cid in common]
            n = len(common)

            d_squared = sum((a - b) ** 2 for a, b in zip(ranks_a, ranks_b))
            rho = 1 - (6 * d_squared) / (n * (n ** 2 - 1))

            quality = "✅" if rho > 0.7 else "⚠" if rho > 0.3 else "❌"
            print(f"    {names[i]:15s} vs {names[j]:15s}: "
                  f"ρ = {rho:.4f} (n={n}) {quality}")

    # ─── Consensus Candidates ───
    if len(names) >= 2:
        print(f"\n  🎯 CONSENSUS CANDIDATES (appear in ALL rankers' top-10):")
        all_top10 = [
            set(r["candidate_id"] for r in sub if r["rank"] <= 10)
            for sub in submissions.values()
        ]
        consensus = all_top10[0]
        for s in all_top10[1:]:
            consensus &= s

        if consensus:
            for cid in sorted(consensus):
                ranks = [rank_maps[name].get(cid, "N/A") for name in names]
                rank_str = ", ".join(
                    f"{names[i]}=#{ranks[i]}" for i in range(len(names))
                )
                print(f"    ✅ {cid}: {rank_str}")
        else:
            print(f"    No candidates appear in ALL rankers' top-10")

        print(f"\n  🎯 CONSENSUS CANDIDATES (appear in ALL rankers' top-25):")
        all_top25 = [
            set(r["candidate_id"] for r in sub if r["rank"] <= 25)
            for sub in submissions.values()
        ]
        consensus25 = all_top25[0]
        for s in all_top25[1:]:
            consensus25 &= s

        if consensus25:
            for cid in sorted(consensus25):
                ranks = [rank_maps[name].get(cid, "N/A") for name in names]
                rank_str = ", ".join(
                    f"{names[i]}=#{ranks[i]}" for i in range(len(names))
                )
                print(f"    ✅ {cid}: {rank_str}")
            print(f"\n    → {len(consensus25)} consensus candidates in top-25")
        else:
            print(f"    No candidates appear in ALL rankers' top-25")

    # ─── Biggest Disagreements ───
    if len(names) >= 2:
        print(f"\n  ⚡ BIGGEST RANK DISAGREEMENTS:")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                common = id_sets[names[i]] & id_sets[names[j]]
                disagreements = []
                for cid in common:
                    ra = rank_maps[names[i]][cid]
                    rb = rank_maps[names[j]][cid]
                    diff = abs(ra - rb)
                    disagreements.append((diff, cid, ra, rb))

                disagreements.sort(reverse=True)
                print(f"\n    {names[i]} vs {names[j]} (top 5 disagreements):")
                for diff, cid, ra, rb in disagreements[:5]:
                    print(f"      {cid}: #{ra} vs #{rb} (diff={diff})")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(encoding='utf-8')

    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <candidates_file> <csv1> [csv2] [csv3] [csv4]")
        print()
        print("Examples:")
        print("  # Evaluate a single ranker:")
        print("  python evaluate.py sample_candidates.json submission_v4.csv")
        print()
        print("  # Compare all 4 rankers:")
        print("  python evaluate.py sample_candidates.json v1.csv v2.csv v3.csv v4.csv")
        sys.exit(1)

    candidates_path = sys.argv[1]
    csv_paths = sys.argv[2:]

    print(f"Loading candidate data from {candidates_path}...")
    candidates = load_candidates(candidates_path)
    print(f"Loaded {len(candidates)} candidates.\n")

    # Load all submissions
    submissions = {}
    for csv_path in csv_paths:
        name = Path(csv_path).stem
        try:
            sub = load_submission(csv_path)
            submissions[name] = sub
            print(f"Loaded {name}: {len(sub)} ranked candidates")
        except Exception as e:
            print(f"Error loading {csv_path}: {e}")

    if not submissions:
        print("No valid submissions loaded!")
        sys.exit(1)

    # Run sanity checks on each
    for name, sub in submissions.items():
        sanity_check(sub, candidates, name)

    # Cross-ranker comparison
    if len(submissions) >= 2:
        compare_rankers(submissions)

    # Final summary
    print(f"\n{'='*70}")
    print(f"  EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"  Candidates evaluated: {len(candidates)}")
    print(f"  Rankers compared: {len(submissions)}")
    print()
    print("  TIPS FOR IMPROVING YOUR RANKER:")
    print("  ─────────────────────────────────")
    print("  • High NON_TECH % → Strengthen title-relevance scoring")
    print("  • Low response rate avg → Increase behavioral signal weight")
    print("  • Many honeypot suspects → Add anti-keyword-stuffing logic")
    print("  • Low cross-ranker agreement → Your approaches capture different")
    print("    signals; consider ensembling (average ranks across rankers)")
    print("  • Narrow score spread → Widen your scoring range for better")
    print("    differentiation between candidates")
    print()


if __name__ == "__main__":
    main()
