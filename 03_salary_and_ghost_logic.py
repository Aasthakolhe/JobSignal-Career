"""
STEP 3: Salary Realism Score + Ghost Job Detection Logic
-----------------------------------------------------------
Two pillars in this step:

PILLAR A — Salary Realism Score (fully real, works on our dataset now)
    Parses salary_range ("50000-65000"), compares each posting's midpoint
    salary against the median for its industry, and flags postings whose
    salary looks like bait (unrealistically high) or is suspiciously vague.

PILLAR B — Ghost Job Detection (logic built now, needs live data later)
    A ghost job is a listing that never closes / gets reposted repeatedly.
    This REQUIRES tracking the same listing across multiple scrapes over
    time — a single historical snapshot (our current dataset) cannot show
    this. So this section defines the real scoring function, and
    demonstrates it on SIMULATED repeated-scrape data so you can see it
    work. It becomes real once Step 5 (the live scraper) starts logging
    daily snapshots of real listings.

Run:
    python 03_salary_and_ghost_logic.py
"""

import os
import pandas as pd
import numpy as np

CLEAN_PATH = os.path.join(os.path.dirname(__file__), "data", "clean_job_postings.csv")


# ============================================================
# PILLAR A: SALARY REALISM SCORE
# ============================================================

def parse_salary_range(salary_str):
    """Turn '50000-65000' into a midpoint number. Returns None if
    missing or malformed."""
    if pd.isna(salary_str):
        return None
    try:
        parts = str(salary_str).split("-")
        if len(parts) != 2:
            return None
        low, high = float(parts[0]), float(parts[1])
        if low <= 0 or high <= 0 or high < low:
            return None
        return (low + high) / 2
    except ValueError:
        return None


def build_industry_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Compute median salary midpoint per industry, using only rows
    with a valid parsed salary. This is our 'fair market rate' reference."""
    df["salary_mid"] = df["salary_range"].apply(parse_salary_range)
    valid = df.dropna(subset=["salary_mid", "industry"])

    benchmarks = valid.groupby("industry")["salary_mid"].agg(["median", "std", "count"])
    benchmarks = benchmarks[benchmarks["count"] >= 5]  # need enough samples to trust the median
    print(f"Built salary benchmarks for {len(benchmarks)} industries "
          f"(from {len(valid):,} postings with valid salary + industry)")
    return benchmarks


def salary_realism_score(row, benchmarks: pd.DataFrame):
    """
    Returns a tuple: (score 0-100, reason string)
    100 = looks realistic, 0 = looks like bait / red flag.
    Logic:
      - No salary listed at all -> neutral-low score (vagueness itself is a mild flag)
      - Salary listed but industry unknown/too few samples -> neutral score
      - Salary way above industry median (z-score > 2) -> LOW score (bait pricing)
      - Salary within normal range -> HIGH score
    """
    salary_mid = row["salary_mid"]
    industry = row["industry"]

    if pd.isna(salary_mid):
        return 55, "No salary listed (mild flag - vagueness is common in scams, but also common in real postings)"

    if pd.isna(industry) or industry not in benchmarks.index:
        return 65, "Salary listed but no industry benchmark available to compare against"

    median = benchmarks.loc[industry, "median"]
    std = benchmarks.loc[industry, "std"] or 1  # avoid divide-by-zero
    z_score = (salary_mid - median) / std

    if z_score > 2:
        return 15, f"Salary is {z_score:.1f} std devs ABOVE industry median (₹{median:,.0f}) — classic bait pricing"
    elif z_score > 1:
        return 50, f"Salary is notably above industry median (₹{median:,.0f}) — worth double-checking"
    else:
        return 95, f"Salary (₹{salary_mid:,.0f}) is consistent with industry median (₹{median:,.0f})"


# ============================================================
# PILLAR B: GHOST JOB DETECTION (logic + simulated demo)
# ============================================================

def ghost_job_score(scrape_history: list) -> tuple:
    """
    Real function — this is what Step 5's live scraper will feed daily.

    scrape_history: list of dicts, each representing one day's scrape of
    the SAME listing, e.g.:
        [{"date": "2026-08-01", "status": "open"},
         {"date": "2026-08-02", "status": "open"}, ...]

    Logic:
      - days_open: how long has this listing been up without closing?
      - repost_count: how many times has it disappeared then reappeared?
      - Long-open + high repost count = classic ghost job signature
        (companies keep it "open" to farm resumes with no real intent to hire)
    """
    if not scrape_history:
        return 50, "No tracking history yet"

    days_open = len(scrape_history)
    reposts = sum(
        1 for i in range(1, len(scrape_history))
        if scrape_history[i]["status"] == "open" and scrape_history[i - 1]["status"] == "closed"
    )

    if days_open > 45 and reposts >= 2:
        return 10, f"Open {days_open} days with {reposts} reposts — strong ghost job signature"
    elif days_open > 30:
        return 40, f"Open {days_open} days without closing — mild ghost job risk"
    else:
        return 90, f"Open {days_open} days — normal listing lifecycle"


def simulate_ghost_job_demo():
    """Demonstrates the ghost job function on realistic FAKE scrape logs,
    since we don't have real daily-tracked data yet."""
    print("\n--- Ghost Job Detection: DEMO on simulated scrape history ---")
    print("(This becomes real once the live scraper in Step 5 is running)\n")

    normal_listing = [{"date": f"2026-08-{d:02d}", "status": "open"} for d in range(1, 15)]
    normal_listing.append({"date": "2026-08-15", "status": "closed"})

    ghost_listing = [{"date": f"2026-06-{d:02d}", "status": "open"} for d in range(1, 30)]
    ghost_listing += [{"date": "2026-07-01", "status": "closed"}]
    ghost_listing += [{"date": f"2026-07-{d:02d}", "status": "open"} for d in range(2, 20)]
    ghost_listing += [{"date": "2026-07-20", "status": "closed"}]
    ghost_listing += [{"date": f"2026-08-{d:02d}", "status": "open"} for d in range(1, 15)]

    for name, history in [("Normal listing (14 days, closes)", normal_listing),
                           ("Ghost listing (75+ days, reposted twice)", ghost_listing)]:
        score, reason = ghost_job_score(history)
        print(f"{name}")
        print(f"  -> Ghost Job Score: {score}/100 | {reason}\n")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    df = pd.read_csv(CLEAN_PATH)
    benchmarks = build_industry_benchmarks(df)

    print("\n--- Salary Realism Score: sample results ---")
    sample = df.dropna(subset=["salary_range"]).sample(10, random_state=42)
    for _, row in sample.iterrows():
        score, reason = salary_realism_score(row, benchmarks)
        print(f"[{row['title'][:35]:<35}] Score: {score:>3}/100 | {reason}")

    # Apply to full dataset and save
    df["salary_mid"] = df["salary_range"].apply(parse_salary_range)
    results = df.apply(lambda r: salary_realism_score(r, benchmarks), axis=1)
    df["salary_realism_score"] = [r[0] for r in results]
    df["salary_realism_reason"] = [r[1] for r in results]

    out_path = os.path.join(os.path.dirname(__file__), "data", "with_salary_scores.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved full dataset with salary realism scores to: {out_path}")

    simulate_ghost_job_demo()
