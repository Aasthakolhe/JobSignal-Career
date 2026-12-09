"""
07_app_main.py — JobSignal Main Entry Point
------------------------------------------------
This is the app you actually run. It handles login/signup, then hands
off to the pages/ folder (Streamlit auto-builds a sidebar nav for
anything in pages/):
    pages/1_Trust_Score_Checker.py
    pages/2_My_History.py

Run:
    streamlit run 07_app_main.py
"""

import streamlit as st
from auth.database import init_db, create_user, verify_user, get_profile, update_profile

st.set_page_config(page_title="JobSignal", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
    .big-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00c6ff, #7d5fff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle { color: #9aa0a6; font-size: 1.05rem; margin-top: 0; }
</style>
""", unsafe_allow_html=True)

init_db()

# ---------------- Session State ----------------
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "username" not in st.session_state:
    st.session_state.username = None


def logout():
    st.session_state.user_id = None
    st.session_state.username = None
    st.rerun()


# ---------------- Already logged in ----------------
if st.session_state.user_id:
    st.markdown('<p class="big-title">🛡️ JobSignal</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="subtitle">Welcome back, {st.session_state.username}!</p>', unsafe_allow_html=True)

    profile = get_profile(st.session_state.user_id)

    if not profile.get("field"):
        st.info("👋 One quick thing before you start — help us personalize your experience.")
        with st.form("onboarding_form"):
            field = st.selectbox(
                "What field are you in?",
                ["Software / IT", "Marketing", "Finance / Accounting", "Healthcare",
                 "Customer Support", "Sales", "Design", "HR / Recruiting",
                 "Engineering (non-software)", "Hospitality", "Other"],
            )
            looking_for = st.text_input(
                "What are you looking for right now?",
                placeholder="e.g. Remote entry-level roles, Senior backend positions..."
            )
            submitted = st.form_submit_button("Save & Continue", type="primary")
            if submitted:
                update_profile(st.session_state.user_id, field, looking_for)
                st.success("Saved! Use the sidebar to navigate.")
                st.rerun()
    else:
        st.write("")
        st.markdown(f"**Field:** {profile['field']}  \n**Looking for:** {profile.get('looking_for') or '—'}")
        st.write("")
        st.info("👈 Use the sidebar to go to **Trust Score Checker** or **My History**.")

        with st.expander("Edit my profile"):
            with st.form("edit_profile_form"):
                field = st.selectbox(
                    "Field",
                    ["Software / IT", "Marketing", "Finance / Accounting", "Healthcare",
                     "Customer Support", "Sales", "Design", "HR / Recruiting",
                     "Engineering (non-software)", "Hospitality", "Other"],
                    index=0,
                )
                looking_for = st.text_input("Looking for", value=profile.get("looking_for", ""))
                if st.form_submit_button("Update"):
                    update_profile(st.session_state.user_id, field, looking_for)
                    st.success("Profile updated.")
                    st.rerun()

    st.write("")
    st.write("")
    if st.button("Log out"):
        logout()

# ---------------- Not logged in: show login/signup ----------------
else:
    st.markdown('<p class="big-title">🛡️ JobSignal</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Know before you apply.</p>', unsafe_allow_html=True)
    st.write("")

    tab_login, tab_signup = st.tabs(["Log In", "Sign Up"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            submitted = st.form_submit_button("Log In", type="primary", use_container_width=True)
            if submitted:
                ok, user_id = verify_user(username, password)
                if ok:
                    st.session_state.user_id = user_id
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

    with tab_signup:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a username", key="signup_user")
            new_password = st.text_input("Choose a password", type="password", key="signup_pass")
            confirm_password = st.text_input("Confirm password", type="password", key="signup_confirm")
            submitted = st.form_submit_button("Create Account", type="primary", use_container_width=True)
            if submitted:
                if not new_username or not new_password:
                    st.error("Please fill in all fields.")
                elif new_password != confirm_password:
                    st.error("Passwords don't match.")
                elif len(new_password) < 6:
                    st.error("Password should be at least 6 characters.")
                else:
                    ok, msg = create_user(new_username, new_password)
                    if ok:
                        st.success("Account created! Please log in from the Log In tab.")
                    else:
                        st.error(msg)
