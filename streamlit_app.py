
import streamlit as st
import numpy as np, math, pandas as pd, altair as alt
from dataclasses import dataclass, asdict

# -------------------------------
# Model & Simulation
# -------------------------------
@dataclass
class Params:
    N: int = 1000
    T: int = 4000
    topology: str = "scalefree"     # "regular" or "scalefree"
    avg_degree: int = 6
    table_size: int = 9
    reshuffle_interval: int = 20
    non_adaptive: bool = True
    beta: float = 6.0
    rake: float = 0.05
    contrib: float = 1.0
    learn_rate: float = 0.003
    decay: float = 0.001
    attention_penalty: float = 0.03
    max_multitables: int = 16
    seed: int = 42
    # correlation
    correlate: bool = True
    corr_degree_kappa: float = 1.0
    corr_capacity_phi: float = 1.0

def set_seed(seed:int): return np.random.default_rng(seed)
def sample_skills(N:int, rng): return rng.beta(2.0,5.0,size=N)

def powerlaw_degrees(N:int, rng):
    alpha = 2.5
    u = rng.random(N)
    k = (1.0 - u) ** (-1.0/(alpha - 1.0))
    return np.clip(k, 1, 200)

def renorm(k, target_avg, min_deg=1, max_deg=200):
    k = k / k.mean() * target_avg
    return np.clip(np.rint(k), min_deg, max_deg).astype(int)

def regular_degrees(N:int, k:int):
    return np.full(N, k, dtype=int)

def desired_tables(deg:int, table_size_minus_1:int, max_tables:int):
    if table_size_minus_1 <= 0: return 1
    desired = int(np.ceil(deg / table_size_minus_1))
    return max(1, min(desired, max_tables))

def build_tables(N:int, degrees:np.ndarray, table_size:int, rng):
    tsm1 = max(1, table_size-1)
    req = [(i, desired_tables(int(degrees[i]), tsm1, 1000)) for i in range(N)]
    req.sort(key=lambda x: x[1], reverse=True)
    tables, open_tables = [], []
    def seat(pid:int):
        for tbl in open_tables:
            if len(tbl) < table_size:
                tbl.append(pid)
                if len(tbl) == table_size:
                    tables.append(tbl[:]); open_tables.remove(tbl)
                return
        open_tables.append([pid])
    for pid, t_need in req:
        for _ in range(t_need):
            seat(pid)
    for tbl in open_tables:
        tables.append(tbl[:])
    return tables

def softmax_probs(eff, beta):
    x = beta * eff
    x -= x.max()
    ex = np.exp(x)
    return ex / ex.sum()

def simulate(p: Params, _progress_bar=None):
    rng = set_seed(p.seed)
    N = p.N
    s = sample_skills(N, rng)

    # capacity correlated with skill
    if p.correlate:
        M = 1 + np.floor((p.max_multitables - 1) * (s ** p.corr_capacity_phi)).astype(int)
    else:
        M = np.full(N, p.max_multitables, dtype=int)

    # degrees
    if p.topology == "regular":
        degrees = regular_degrees(N, p.avg_degree)
    else:
        base = powerlaw_degrees(N, rng)
        if p.correlate:
            scaled = base * (1e-6 + s ** p.corr_degree_kappa)
            degrees = renorm(scaled, p.avg_degree)
        else:
            degrees = renorm(base, p.avg_degree)

    # initialize bankrolls
    bankroll = np.zeros(N, dtype=float)
    history = np.zeros((p.T, N), dtype=float)  # bankroll trajectories

    tables_cache = None
    tables_start = -1
    multi_count_cache = None

    for t in range(p.T):
        # reseat tables every reshuffle_interval
        if (t == 0) or ((t - tables_start) >= p.reshuffle_interval):
            cap = (p.table_size - 1) * M
            deg_cap = np.minimum(degrees, cap)
            tables_cache = build_tables(N, deg_cap, p.table_size, rng)
            tables_start = t
            multi_count_cache = None

        if multi_count_cache is None:
            counts = np.zeros(N, dtype=int)
            for tbl in tables_cache:
                for pid in tbl:
                    counts[pid] += 1
            multi_count_cache = counts

        for tbl in tables_cache:
            players = np.array(tbl, dtype=int)
            Ti = multi_count_cache[players]

            # effective skill with attention penalty
            s_eff = s[players] * np.maximum(0.0, 1.0 - p.attention_penalty * (Ti - 1))
            prob = softmax_probs(s_eff, p.beta)
            winner_local = rng.choice(len(players), p=prob)
            winner = int(players[winner_local])

            # --- simple payoff model ---
            bankroll[players] -= 1.0
            bankroll[winner] += (len(players) - 1) * (1.0 - p.rake)

            # adaptive skill update
            if not p.non_adaptive:
                y = np.zeros(len(players))
                y[winner_local] = 1.0
                update = p.learn_rate * (y - prob) - p.decay * (s[players] - s.mean())
                s[players] = np.clip(s[players] + update, 0.0, 1.0)

        # record bankrolls each round
        history[t, :] = bankroll

        # update progress bar
        if _progress_bar is not None and (t % max(1, p.T // 100) == 0):
            _progress_bar.progress((t + 1) / p.T, text=f"Round {t+1}/{p.T}")

    # --- after all rounds ---

    # correlation per round
    corr_series = np.zeros(p.T)
    for t in range(p.T):
        if np.std(history[t, :]) > 1e-9:
            corr_series[t] = np.corrcoef(s, history[t, :])[0, 1]
        else:
            corr_series[t] = 0.0

    final_corr = float(corr_series[-1])

    # volatility: std of bankrolls across players
    avg_volatility = float(history.std(axis=0, ddof=1).mean())

    stats = {
        "final_skill_perf_corr": final_corr,
        "avg_volatility": avg_volatility,
    }

    df = pd.DataFrame({
        "player": np.arange(N),
        "skill": s,
        "degree": degrees,
        "capacity": M,
        "bankroll": bankroll
    })

    if _progress_bar is not None:
        _progress_bar.progress(1.0, text="Done")

    return history, corr_series, stats, df





# -------------------------------
# UI
# -------------------------------
st.set_page_config(page_title="Poker-like Network Model", layout="wide")
st.title("Poker‑like Network Model (Correlated Multitabling)")

with st.sidebar:
    st.header("Controls")
    topology = st.selectbox("Topology", ["regular","scalefree"], index=1)
    N = st.slider("Players (N)", 200, 5000, 2500, 100)
    T = st.slider("Rounds (T)", 500, 10000, 1000, 500)
    avg_degree = st.slider("Average degree", 1, 40, 6, 1)
    table_size = st.slider("Table size (max seats)", 2, 12, 9, 1)
    reshuffle = st.slider("Reseat every X rounds", 1, 200, 20, 1)
    regime = st.radio("Regime", ["Non‑adaptive","Adaptive"], index=0, horizontal=True)
    beta = st.slider("Skill sharpness β", 0.5, 20.0, 6.0, 0.5)
    rake = st.slider("Rake", 0.0, 0.2, 0.05, 0.005)
    contrib = st.slider("Contribution per player (c)", 0.1, 5.0, 1.0, 0.1)
    gamma = st.slider("Attention penalty (γ)", 0.0, 0.2, 0.03, 0.005)
    eta = st.slider("Learn rate (η)", 0.0, 0.02, 0.003, 0.001)
    lam = st.slider("Mean reversion (λ)", 0.0, 0.02, 0.001, 0.001)
    seed = st.number_input("Seed", value=42, step=1)
    st.markdown("**Correlation (skill → multitabling)**")
    correlate = st.checkbox("Enable correlation", value=True)
    kappa = st.slider("Degree boost exponent κ", 0.0, 3.0, 1.0, 0.1)
    phi = st.slider("Capacity boost exponent φ", 0.0, 3.0, 1.0, 0.1)
    mcap = st.slider("Max multitables (cap)", 1, 32, 16, 1)

p = Params(N=N, T=T, topology=topology, avg_degree=avg_degree, table_size=table_size,
           reshuffle_interval=reshuffle, non_adaptive=(regime=="Non‑adaptive"),
           beta=beta, rake=rake, contrib=contrib, attention_penalty=gamma,
           learn_rate=eta, decay=lam, seed=int(seed),
           correlate=correlate, corr_degree_kappa=kappa, corr_capacity_phi=phi,
           max_multitables=mcap)

# Run simulation when button is clicked
if 'simulation_results' not in st.session_state:
    st.session_state.simulation_results = None

if st.sidebar.button("🔄 Run Simulation"):
    with st.spinner("Running simulation..."):
        progress_bar = st.progress(0, text="Initializing...")
        try:
            st.session_state.simulation_results = simulate(p, progress_bar)
            st.rerun()
        finally:
            progress_bar.empty()

if st.session_state.simulation_results is not None:
    history, corr_series, stats, df = st.session_state.simulation_results

    colA, colB = st.columns([1,1])

    # --- Left column: scatter plot + results preview ---
    with colA:
        st.subheader("Skill vs Final Performance")
        st.caption("Scatter plot: players’ skill vs their final bankroll after all rounds.")
        ch_scatter = alt.Chart(df).mark_circle(size=25, opacity=0.5).encode(
            x=alt.X("skill:Q", title="Skill"),
            y=alt.Y("bankroll:Q", title="Final bankroll (performance)")
        ).properties(title="Skill vs Performance")
        st.altair_chart(ch_scatter, use_container_width=True)

        st.subheader("Results (preview)")
        st.dataframe(df.head(20))  # show first 20 players

    # --- Right column: correlation + volatility ---
    with colB:
        st.subheader("Performance Metrics")
        st.metric("Final correlation (skill vs performance)", f"{stats['final_skill_perf_corr']:.3f}")
        st.metric("Average volatility (std of bankrolls)", f"{stats['avg_volatility']:.3f}")

        corr_df = pd.DataFrame({
            "round": np.arange(1, len(corr_series) + 1),
            "correlation": corr_series
        })
        ch_corr = alt.Chart(corr_df).mark_line().encode(
            x=alt.X("round:Q", title="Round"),
            y=alt.Y("correlation:Q", title="Skill ↔ Performance correlation")
        ).properties(title="Correlation trend over time")
        st.altair_chart(ch_corr, use_container_width=True)

        with st.expander("Show full parameters JSON"):
            st.json(asdict(p))
else:
    st.info("Click 'Run Simulation' to start")
    st.stop()


