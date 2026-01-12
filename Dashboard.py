import math
import os
import re
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Optional auto-refresh for big screens
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except Exception:
    HAS_AUTOREFRESH = False

# ---------------------- App Config ----------------------
st.set_page_config(page_title="🏏 DataDash Live Dashboard", layout="wide", initial_sidebar_state="expanded")

# ---------------------- CSS Styling ----------------------
BROADCAST_CSS = """
<style>
/* Sticky scoreboard */
.score-banner {
  position: sticky;
  top: 0;
  z-index: 999;
  background: linear-gradient(90deg, #0f172a, #1e293b);
  color: white;
  padding: 15px;
  border-radius: 12px;
  margin-bottom: 20px;
  box-shadow: 0 6px 24px rgba(0,0,0,0.4);
  border: 1px solid rgba(255,255,255,0.1);
}

/* Player card frame */
.player-card {
  border: 2px solid rgba(255,255,255,0.08);
  border-radius: 16px;
  padding: 10px;
  text-align: center;
  background: rgba(2,6,23,0.4);
  transition: transform 0.2s;
}

/* Glow for active roles */
.glow-batter { box-shadow: 0 0 15px rgba(34,197,94,0.3); border-color: rgba(34,197,94,0.6); }
.glow-bowler { box-shadow: 0 0 15px rgba(59,130,246,0.3); border-color: rgba(59,130,246,0.6); }
.glow-out    { box-shadow: 0 0 15px rgba(239,68,68,0.4); border-color: rgba(239,68,68,0.8); }

/* Hide Streamlit elements for Big Screen Mode */
.big-screen .stSidebar { display: none; }
.big-screen [data-testid="stHeader"] { display: none; }
.big-screen [data-testid="stToolbar"] { display: none; }
.big-screen footer { display: none; }
</style>
"""
st.markdown(BROADCAST_CSS, unsafe_allow_html=True)

# ---------------------- Helpers (Dynamic Config) ----------------------
def get_config():
    return st.session_state.match_config

def balls_to_overs_str(balls: int) -> str:
    conf = get_config()
    overs = balls // conf["balls_per_over"]
    balls_in_over = balls % conf["balls_per_over"]
    return f"{overs}.{balls_in_over}"

def safe_div(a, b, default=0.0):
    return a / b if b else default

def current_run_rate(runs: int, balls: int) -> float:
    conf = get_config()
    overs = balls / conf["balls_per_over"]
    return safe_div(runs, overs, 0.0)

def required_run_rate(target: int, runs: int, balls_left: int) -> Optional[float]:
    conf = get_config()
    req = target - runs
    if req <= 0:
        return 0.0
    overs_left = balls_left / conf["balls_per_over"]
    return safe_div(req, overs_left, None)

def project_score(runs: int, balls: int) -> int:
    conf = get_config()
    rr = current_run_rate(runs, balls)
    proj = rr * conf["total_overs"]
    return int(round(proj))

def last_n_runs(df: pd.DataFrame, n: int = 6) -> int:
    if df.empty:
        return 0
    return int(df.tail(n)["total_runs"].sum())

def commentary_for_ball(row: pd.Series) -> str:
    r = int(row.get("total_runs", 0))
    w = bool(row.get("is_wicket", False))
    name = str(row.get("striker", "Batter"))
    bowler = str(row.get("bowler", "Bowler"))
    extra = row.get("extras_type", None)

    if w:
        return f"WICKET! {name} falls. {bowler} strikes!"
    if extra in ("Wide", "No Ball"):
        return f"{extra}! Bonus run."
    if r == 0:
        return f"Dot ball. {bowler} on the money."
    if r == 4:
        return f"FOUR! {name} finds the gap."
    if r == 6:
        return f"SIX! {name} sends it out of the park!"
    return f"{r} run{'s' if r>1 else ''} taken."

def simple_win_probability(state) -> Optional[float]:
    if state["current_innings"] != 2:
        return None
    
    conf = get_config()
    total_balls_match = conf["total_overs"] * conf["balls_per_over"]

    target = state["target"]
    df2 = state["balls"][1]
    runs = int(df2["total_runs"].sum()) if not df2.empty else 0
    wickets = int(df2["is_wicket"].sum()) if not df2.empty else 0
    balls_bowled = len(df2)
    balls_left = total_balls_match - balls_bowled
    runs_needed = max(target - runs, 0)

    if balls_left <= 0:
        return 100.0 if runs >= target else 0.0

    rpb_needed = safe_div(runs_needed, balls_left, 100.0)
    wickets_left = max(conf["max_wickets"] - wickets, 0)
    momentum = last_n_runs(df2, n=6)

    # Simple sigmoid logic
    x = (
        -1.4 * (rpb_needed - 1.2)  
        + 0.35 * wickets_left
        + 0.05 * momentum
    )
    prob = 1 / (1 + math.exp(-x)) * 100

    if runs_needed == 0:
        prob = 100.0
    if wickets_left == 0 and runs < target:
        prob = 0.0
    return float(round(prob, 1))

def normalize_filename(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s

def get_player_image_path(name: str) -> str:
    base = normalize_filename(name)
    # Check current directory images folder
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG"):
        path = os.path.join("images", f"{base}{ext}")
        if os.path.exists(path):
            return path
    return ""  # Return empty if not found, let UI handle placeholder

def player_card(name: str, role: str, highlight_class: str = "", width: int = 200):
    img_path = get_player_image_path(name)
    cap = f"<b>{role}</b><br>{name}"
    
    st.markdown(f"""
    <div class="player-card {highlight_class}">
        <div style="height:{width}px; display:flex; align-items:center; justify-content:center; overflow:hidden; margin-bottom:5px;">
            {f'<img src="{img_path}" style="max-height:100%; max-width:100%; border-radius:8px;">' if img_path else f'<div style="font-size:40px;">🏏</div>'}
        </div>
        <div style="font-size:1.1rem; line-height:1.2;">{cap}</div>
    </div>
    """, unsafe_allow_html=True)

def recalc_scorecards(state):
    conf = get_config()
    scorecards = []
    by_innings = []
    for inn in [0, 1]:
        df = state["balls"][inn]
        runs = int(df["total_runs"].sum()) if not df.empty else 0
        wickets = int(df["is_wicket"].sum()) if not df.empty else 0
        balls_bowled = len(df)
        rr = current_run_rate(runs, balls_bowled)
        proj = project_score(runs, balls_bowled) if balls_bowled > 0 else 0
        by_innings.append({"runs": runs, "wickets": wickets, "balls": balls_bowled, "rr": rr, "proj": proj})

        bat = df.groupby("striker").agg(
            runs_bat=("runs_bat", "sum"),
            balls=("runs_bat", "count"),
            x4=("is_four", "sum"),
            x6=("is_six", "sum"),
        ).reset_index()
        if not bat.empty:
            bat["SR"] = (bat["runs_bat"] / bat["balls"]).replace([np.inf, np.nan], 0) * 100

        bowl = df.groupby("bowler").agg(
            runs_conceded=("total_runs", "sum"),
            balls=("total_runs", "count"),
            wickets=("is_wicket", "sum"),
            dots=("is_dot", "sum"),
        ).reset_index()
        if not bowl.empty:
            bowl["overs"] = bowl["balls"] / conf["balls_per_over"]
            bowl["Econ"] = (bowl["runs_conceded"] / bowl["overs"]).replace([np.inf, np.nan], 0)

        scorecards.append({"bat": bat, "bowl": bowl})

    state["score_by_innings"] = by_innings
    state["scorecards"] = scorecards

def ensure_state():
    if "init" in st.session_state:
        return
    st.session_state.init = True
    
    # Defaults
    st.session_state.match_config = {
        "total_overs": 5,
        "balls_per_over": 4,
        "max_wickets": 6
    }
    
    st.session_state.team_names = ["Team A", "Team B"]
    st.session_state.toss_winner = 0
    st.session_state.opted_to = "Bat"
    st.session_state.current_innings = 1
    st.session_state.target = 0

    base_cols = [
        "innings", "ball_no", "over", "ball_in_over",
        "striker", "non_striker", "bowler",
        "runs_bat", "extras", "extras_type", "total_runs",
        "is_wicket", "wicket_kind", "wicket_player",
        "is_dot", "is_four", "is_six",
        "ts", "comment"
    ]
    st.session_state.balls = [pd.DataFrame(columns=base_cols), pd.DataFrame(columns=base_cols)]
    st.session_state.score_by_innings = [{}, {}]
    st.session_state.scorecards = [{}, {}]
    st.session_state.innings_completed = [False, False]
    st.session_state.timeline_msgs = []
    st.session_state.last_event_ball_key = None
    st.session_state.view_mode = "Scorer / Admin" 

    recalc_scorecards(st.session_state)

def append_ball(
    innings_idx: int,
    striker: str,
    non_striker: str,
    bowler: str,
    runs_bat: int,
    extras: int,
    extras_type: Optional[str],
    is_wicket: bool,
    wicket_kind: Optional[str],
    wicket_player: Optional[str],
    comment: str,
):
    state = st.session_state
    conf = get_config()
    df = state["balls"][innings_idx]
    
    ball_no = len(df) + 1
    over = (ball_no - 1) // conf["balls_per_over"] + 1
    ball_in_over = (ball_no - 1) % conf["balls_per_over"] + 1
    total_runs = int(runs_bat) + int(extras)

    row = {
        "innings": innings_idx + 1,
        "ball_no": ball_no,
        "over": over,
        "ball_in_over": ball_in_over,
        "striker": striker.strip() or "Batter",
        "non_striker": non_striker.strip() or "Partner",
        "bowler": bowler.strip() or "Bowler",
        "runs_bat": int(runs_bat),
        "extras": int(extras),
        "extras_type": extras_type if extras_type not in ("None", None) else None,
        "total_runs": total_runs,
        "is_wicket": bool(is_wicket),
        "wicket_kind": wicket_kind if is_wicket else None,
        "wicket_player": wicket_player if is_wicket else None,
        "is_dot": total_runs == 0,
        "is_four": int(runs_bat) == 4,
        "is_six": int(runs_bat) == 6,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "comment": comment.strip(),
    }

    state["balls"][innings_idx] = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    recalc_scorecards(state)

    df_new = state["balls"][innings_idx]
    msg = commentary_for_ball(df_new.iloc[-1])
    state["timeline_msgs"].append(f"{balls_to_overs_str(ball_no)}: {msg}")

    state["last_event_ball_key"] = f"{innings_idx}-{ball_no}"

    runs = int(df_new["total_runs"].sum())
    wickets = int(df_new["is_wicket"].sum())
    
    total_balls_match = conf["total_overs"] * conf["balls_per_over"]
    
    if ball_no >= total_balls_match or wickets >= conf["max_wickets"]:
        state["innings_completed"][innings_idx] = True
        if innings_idx == 0:
            state["target"] = runs + 1
            state["current_innings"] = 2
        else:
            state["current_innings"] = 2

def undo_last_ball(innings_idx: int):
    state = st.session_state
    df = state["balls"][innings_idx]
    if df.empty:
        return
    state["balls"][innings_idx] = df.iloc[:-1].reset_index(drop=True)
    recalc_scorecards(state)
    if state["timeline_msgs"]:
        state["timeline_msgs"].pop()

# ---------------------- Init ----------------------
ensure_state()
state = st.session_state
conf = get_config()

# ---------------------- Sidebar & View Mode ----------------------
view_mode = st.sidebar.radio(
    "👀 View Mode", 
    ["Scorer / Admin", "Big Screen (Spectator)"], 
    index=0
)

# Apply CSS for Big Screen Mode
if view_mode == "Big Screen (Spectator)":
    st.markdown('<div class="big-screen"></div>', unsafe_allow_html=True)
    if HAS_AUTOREFRESH:
        st_autorefresh(interval=3000, key="spectator_refresh")

if view_mode == "Scorer / Admin":
    with st.sidebar:
        st.divider()
        st.header("⚙️ Match Rules")
        
        # Only allow changing rules if no balls have been bowled yet
        has_started = len(state["balls"][0]) > 0 or len(state["balls"][1]) > 0
        
        n_overs = st.number_input("Total Overs", min_value=1, max_value=50, value=state["match_config"]["total_overs"], disabled=has_started)
        n_balls = st.number_input("Balls per Over", min_value=1, max_value=10, value=state["match_config"]["balls_per_over"], disabled=has_started)
        n_wkt = st.number_input("Max Wickets (Players - 1)", min_value=1, max_value=10, value=state["match_config"]["max_wickets"], disabled=has_started)
        
        if not has_started:
            state["match_config"]["total_overs"] = n_overs
            state["match_config"]["balls_per_over"] = n_balls
            state["match_config"]["max_wickets"] = n_wkt
        elif n_overs != state["match_config"]["total_overs"]:
             st.warning("Cannot change rules after match starts.")

        st.divider()
        st.header("📋 Teams")
        team_a = st.text_input("Team A", value=state["team_names"][0])
        team_b = st.text_input("Team B", value=state["team_names"][1])
        state["team_names"] = [team_a or "Team A", team_b or "Team B"]

        toss = st.selectbox(
            "Toss winner",
            options=[0, 1],
            format_func=lambda i: state["team_names"][i],
            index=state.get("toss_winner", 0),
        )
        state["toss_winner"] = toss
        opted = st.selectbox("Opted to", options=["Bat", "Bowl"],
                             index=0 if state.get("opted_to", "Bat") == "Bat" else 1)
        state["opted_to"] = opted

        st.divider()
        st.subheader("Control")
        curr_inn = st.radio("Force Innings", options=[1, 2], horizontal=True, index=state["current_innings"] - 1)
        if curr_inn != state["current_innings"]:
             state["current_innings"] = curr_inn
        
        if st.button("🔴 Reset Match Data", type="primary"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

# ---------------------- Logic Prep ----------------------
if state["toss_winner"] == 0 and state["opted_to"] == "Bat":
    batting_order = [0, 1]
elif state["toss_winner"] == 0 and state["opted_to"] == "Bowl":
    batting_order = [1, 0]
elif state["toss_winner"] == 1 and state["opted_to"] == "Bat":
    batting_order = [1, 0]
else:
    batting_order = [0, 1]

batting_team_name = state["team_names"][batting_order[0 if state["current_innings"] == 1 else 1]]
bowling_team_name = state["team_names"][batting_order[1 if state["current_innings"] == 1 else 0]]

# ---------------------- Header ----------------------
st.title("🏏 Live Match Center")
st.markdown(f"### **{batting_team_name}** vs **{bowling_team_name}**")
st.caption(f"Innings {state['current_innings']} | {conf['total_overs']} Overs Match")

# ---------------------- Score Banner ----------------------
sb = state["score_by_innings"][state["current_innings"] - 1]
if not sb:
    sb = {"runs": 0, "wickets": 0, "balls": 0, "rr": 0.0, "proj": 0}

banner = st.container()
with banner:
    st.markdown('<div class="score-banner">', unsafe_allow_html=True)
    c1, c2, c3, c4, c5, c6 = st.columns([1.5, 1, 1, 1, 1, 2])
    
    with c1:
        st.metric("SCORE", f"{sb['runs']}/{sb['wickets']}")
    with c2:
        st.metric("OVERS", balls_to_overs_str(sb['balls']))
    with c3:
        st.metric("CRR", f"{sb['rr']:.2f}")
    with c4:
        # Target logic
        if state["current_innings"] == 2:
             st.metric("TARGET", state["target"])
        else:
             st.metric("PROJ", f"{sb['proj']}")
    with c5:
         if state["current_innings"] == 2:
            balls_left = (conf["total_overs"]*conf["balls_per_over"]) - sb["balls"]
            rrr = required_run_rate(state["target"], sb['runs'], balls_left)
            st.metric("REQ", "-" if rrr is None else f"{rrr:.2f}")
         else:
            st.metric("TARGET", "-")
    with c6:
        # Win Probability
        wp = simple_win_probability(state)
        val = wp if wp is not None else 50.0
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=val, number={'suffix': "%"},
            title={'text': "Win Prob"},
            gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "green" if val >= 50 else "red"}}
        ))
        fig_g.update_layout(height=120, margin=dict(l=10, r=10, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})
        
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------------- Player Cards (Always Visible) ----------------------
inn_idx_current = state["current_innings"] - 1
df_curr_inn = state["balls"][inn_idx_current]
latest = df_curr_inn.iloc[-1] if not df_curr_inn.empty else None
striker_now = latest["striker"] if latest is not None else "Batter"
nonstriker_now = latest["non_striker"] if latest is not None else "Partner"
bowler_now = latest["bowler"] if latest is not None else "Bowler"

c_left, c_mid, c_right = st.columns(3)
with c_left:
    player_card(striker_now, "Striker", "glow-batter")
with c_mid:
    player_card(nonstriker_now, "Non-Striker", "glow-batter")
with c_right:
    player_card(bowler_now, "Bowler", "glow-bowler")

st.divider()

# ---------------------- SCORER INPUT AREA (Hidden for Spectators) ----------------------
if view_mode == "Scorer / Admin":
    st.markdown("### 📝 Scorer Console")
    inn_idx = state["current_innings"] - 1
    disabled = state["innings_completed"][inn_idx]
    
    with st.container(border=True):
        with st.form("ball_form", clear_on_submit=False):
            colA, colB, colC = st.columns(3)
            striker = colA.text_input("Striker", value=striker_now)
            non_striker = colB.text_input("Non-striker", value=nonstriker_now)
            bowler = colC.text_input("Bowler", value=bowler_now)
            
            st.divider()

            c1, c2, c3 = st.columns(3)
            runs_bat = c1.number_input("Runs off Bat", 0, 6, 0)
            extras_type = c2.selectbox("Extras Type", ["None", "Wide", "No Ball", "Bye", "Leg Bye"])
            extras = c3.number_input("Extras Runs", 0, 6, 0)

            c4, c5 = st.columns([1, 2])
            is_wicket = c4.checkbox("Is Wicket?")
            wicket_kind = c5.selectbox("Dismissal Type", ["", "Bowled", "Caught", "LBW", "Run Out", "Stumped"], disabled=not is_wicket)
            wicket_player = st.text_input("Dismissed Player", value=striker if is_wicket else "", disabled=not is_wicket)

            comment = st.text_input("Commentary Note")
            
            submitted = st.form_submit_button("LOG BALL", type="primary", use_container_width=True, disabled=disabled)
        
        if submitted and not disabled:
            append_ball(inn_idx, striker, non_striker, bowler, runs_bat, extras, extras_type, is_wicket, wicket_kind, wicket_player, comment)
            st.rerun()

    # Undo / Next Actions
    u1, u2 = st.columns(2)
    if u1.button("↩️ Undo Last Ball"):
        undo_last_ball(inn_idx)
        st.rerun()
    
    if u2.button("🏁 End Innings Manually"):
        state["innings_completed"][inn_idx] = True
        if inn_idx == 0:
             sb0 = state["score_by_innings"][0]
             state["target"] = int(sb0.get("runs", 0)) + 1
             state["current_innings"] = 2
        st.rerun()

else:
    # SPECTATOR VIEW - Placeholder for animation or empty
    if not df_curr_inn.empty:
        last = df_curr_inn.iloc[-1]
        if last['is_six']:
             st.info(f"🚀 LAST BALL: SIX RUNS by {last['striker']}!")
        elif last['is_four']:
             st.info(f"⚡ LAST BALL: FOUR RUNS by {last['striker']}!")
        elif last['is_wicket']:
             st.error(f"❌ LAST BALL: WICKET! {last['wicket_player']} is out.")
        else:
             msg = commentary_for_ball(last)
             st.caption(f"Last Ball: {msg}")

# ---------------------- TABS (Stats & Visuals) ----------------------
tabs = st.tabs(["📊 Overview", "🏏 Batting", "🥎 Bowling", "🎨 Visuals", "📜 Summary"])

# ... (Overview Tab)
with tabs[0]:
    df_curr = state["balls"][state["current_innings"] - 1]
    
    # Graphs
    fig = go.Figure()
    for inn_idx in [0, 1]:
        dfi = state["balls"][inn_idx]
        if dfi.empty: continue
        dfi = dfi.copy()
        dfi["cum_runs"] = dfi["total_runs"].cumsum()
        name_t = state['team_names'][batting_order[inn_idx]]
        fig.add_trace(go.Scatter(x=dfi["ball_no"], y=dfi["cum_runs"], mode="lines+markers", name=f"{name_t} (Inn {inn_idx+1})"))
    
    fig.update_layout(title="Run Progression", xaxis_title="Ball No", yaxis_title="Total Runs", height=350, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

# ... (Batting Tab)
with tabs[1]:
    for inn_idx in [0, 1]:
        sc = state["scorecards"][inn_idx]
        if sc and sc.get("bat") is not None and not sc["bat"].empty:
            team_n = state['team_names'][batting_order[inn_idx]]
            st.caption(f"{team_n} Batting")
            st.dataframe(sc["bat"], use_container_width=True, hide_index=True)

# ... (Bowling Tab)
with tabs[2]:
    for inn_idx in [0, 1]:
        sc = state["scorecards"][inn_idx]
        if sc and sc.get("bowl") is not None and not sc["bowl"].empty:
            team_n = state['team_names'][batting_order[1 if inn_idx==0 else 0]] # Bowling team
            st.caption(f"{team_n} Bowling")
            st.dataframe(sc["bowl"], use_container_width=True, hide_index=True)

# ... (Visuals Tab)
with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        inn_idx = state["current_innings"] - 1
        df = state["balls"][inn_idx]
        if not df.empty:
            outcome_counts = df['total_runs'].value_counts()
            fig_p = px.pie(values=outcome_counts.values, names=outcome_counts.index, title="Scoring Areas (Runs)", hole=0.4)
            st.plotly_chart(fig_p, use_container_width=True)
    with c2:
        # MVP Logic
        impact = {}
        for inn_idx in [0, 1]:
            df_i = state["balls"][inn_idx]
            if df_i.empty: continue
            
            bat = df_i.groupby("striker").agg(r=("runs_bat","sum"), b=("runs_bat","count"), x4=("is_four","sum"), x6=("is_six","sum")).reset_index()
            for _, r in bat.iterrows():
                sr = (r["r"]/r["b"]*100) if r["b"] else 0
                pts = r["r"] + r["x4"] + 2*r["x6"] + (0.1*sr)
                impact[r["striker"]] = impact.get(r["striker"],0) + pts
                
            bowl = df_i.groupby("bowler").agg(w=("is_wicket","sum"), d=("is_dot","sum")).reset_index()
            for _, r in bowl.iterrows():
                pts = (20*r["w"]) + (1*r["d"])
                impact[r["bowler"]] = impact.get(r["bowler"],0) + pts
        
        if impact:
            mvp_name = max(impact, key=impact.get)
            st.success(f"🏆 Current MVP: **{mvp_name}** ({int(impact[mvp_name])} pts)")
            player_card(mvp_name, "MVP Leader", "glow-batter", width=150)

# ... (Summary Tab)
with tabs[4]:
    # Match Result logic
    if state["innings_completed"][0] and state["innings_completed"][1]:
         r1 = int(state["score_by_innings"][0]["runs"])
         w1 = int(state["score_by_innings"][0]["wickets"])
         r2 = int(state["score_by_innings"][1]["runs"])
         w2 = int(state["score_by_innings"][1]["wickets"])
         t1 = state["team_names"][batting_order[0]]
         t2 = state["team_names"][batting_order[1]]
         
         if r2 > r1:
             st.title(f"🎉 {t2} WIN!")
             st.write(f"Won by {conf['max_wickets'] - w2} wickets")
         elif r1 > r2:
             st.title(f"🎉 {t1} WIN!")
             st.write(f"Won by {r1 - r2} runs")
         else:
             st.title("🤝 MATCH TIED!")
    
    st.markdown("---")
    st.write("### Commentary Log")
    for msg in state["timeline_msgs"][::-1]:
        st.text(msg)