"""
pages/2_My_History.py
------------------------
Shows the logged-in user's full check history as a table, plus
gamified summary stats ("You've checked 12 postings, avoided 3
high-risk ones").
"""

import os
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from auth.database import get_user_history, get_user_stats

st.set_page_config(page_title="My History", page_icon="📊", layout="centered")

if not st.session_state.get("user_id"):
    st.warning("Please log in first.")
    st.stop()

st.markdown("""
<style>
    .stat-card {
        background: #1c1f26; border-radius: 14px; padding: 18px;
        text-align: center; border: 1px solid #2a2e37;
    }
    .stat-number { font-size: 2.2rem; font-weight: 800; }
    .stat-label { color: #9aa0a6; font-size: 0.9rem; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

st.title("📊 My History & Stats")

user_id = st.session_state.user_id
stats = get_user_stats(user_id)
history = get_user_history(user_id)

if stats["total_checked"] == 0:
    st.info("You haven't checked any job postings yet. Head to **Trust Score Checker** in the sidebar to get started!")
else:
    # ---------------- Gamified stat cards ----------------
    st.subheader(f"You've checked {stats['total_checked']} posting{'s' if stats['total_checked'] != 1 else ''} so far 🎯")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number" style="color:#e74c3c;">{stats['high_risk_avoided']}</div>
            <div class="stat-label">🚨 High-Risk Avoided</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number" style="color:#f1c40f;">{stats['worth_a_look']}</div>
            <div class="stat-label">⚠️ Worth a Closer Look</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number" style="color:#2ecc71;">{stats['likely_genuine']}</div>
            <div class="stat-label">✅ Likely Genuine</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # A little encouragement message based on their activity
    if stats["high_risk_avoided"] >= 3:
        st.success(f"🛡️ Nice work — you've dodged {stats['high_risk_avoided']} potential scam postings using JobSignal!")
    elif stats["high_risk_avoided"] > 0:
        st.info(f"🛡️ You've already caught {stats['high_risk_avoided']} risky posting(s). Keep checking before you apply!")

    st.write("")
    st.subheader("Full History")

    df = pd.DataFrame(history)
    df["checked_at"] = pd.to_datetime(df["checked_at"]).dt.strftime("%b %d, %Y  %I:%M %p")
    df = df.rename(columns={
        "job_title": "Job Title",
        "trust_score": "Trust Score",
        "verdict": "Verdict",
        "checked_at": "Checked At",
    })

    def highlight_verdict(row):
        color = {
            "High Risk": "background-color: #3a1f1f",
            "Worth a Closer Look": "background-color: #3a331a",
            "Likely Genuine": "background-color: #1a3320",
        }.get(row["Verdict"], "")
        return [color] * len(row)

    st.dataframe(
        df.style.apply(highlight_verdict, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download my history as CSV", csv, "my_jobsignal_history.csv", "text/csv")
