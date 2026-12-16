"""
Music Genre Relationship Explorer & Recommender  -  Phase 4 interactive dashboard
Big Data Analytics project (Apache Spark / PySpark).

The heavy lifting (Spark reshaping, feature engineering, ALS, KMeans, PCA) happens in the notebook
02_03_genre_relationship_pyspark_eda_ml.ipynb. This dashboard presents the exported results.

Run:  streamlit run app.py
"""
from pathlib import Path
import re, json, html
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
ACCENT = "#D4577F"
PALETTE = [ACCENT, "#8D929B", "#D5D8DD", "#5B8DB8", "#A58BC9", "#E0A83A", "#7FAE8B", "#4FA3A5", "#8FA3B5", "#C98C6B"]
BG, PANEL, PANEL2, LINE = "#0D0E10", "#15171A", "#1C1F23", "#2A2D33"
TEXT, SOFT, MUTED = "#E8E9EB", "#C4C7CD", "#8D929B"
INK = TEXT
TEAM = [("Helen George", "692400564"), ("Lojine Samer", "692400196"), ("Jana Ahmed", "692400492"),
        ("Omar Ahmed", "692400715"), ("Mazen Mohamed", "692400275")]
TOP_K_MAX = 20

st.set_page_config(page_title="Music Genre Relationship Explorer", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
.stApp {{ background: {BG}; color: {TEXT}; }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 4.4rem; padding-bottom: 3rem; max-width: 1440px; }}
h1, h2, h3 {{ color: {TEXT}; letter-spacing: -.01em; }}
h3 {{ font-size: 1.08rem !important; font-weight: 600 !important; }}
code {{ background: {PANEL2}; color: {SOFT}; border-radius: 4px; }}

/* hero */
.hero {{ padding-bottom: 1.5rem; margin-bottom: 1.4rem; border-bottom: 1px solid {LINE}; }}
.hero .eyebrow {{ font-size: .7rem; letter-spacing: .16em; text-transform: uppercase; color: {ACCENT}; font-weight: 600; margin-bottom: .7rem; }}
.hero h1 {{ font-weight: 700 !important; font-size: 2.2rem !important; line-height: 1.15 !important; color: #FFFFFF !important; margin: 0 0 .8rem 0 !important; padding: 0 !important; letter-spacing: -.02em; }}
.hero p {{ color: {SOFT}; font-size: .98rem; line-height: 1.65; max-width: 60rem; margin: 0; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.1rem; }}
.chips span {{ border: 1px solid #3A3E45; background: {PANEL}; color: {SOFT}; font-size: .76rem; padding: 4px 12px; border-radius: 999px; }}

/* KPI strip */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 0 0 1.6rem 0; }}
.kpi {{ background: {PANEL}; border: 1px solid {LINE}; border-top: 2px solid {ACCENT}; border-radius: 10px; padding: 15px 17px 14px; }}
.kpi .l {{ font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; font-weight: 600; line-height: 1.35; }}
.kpi .v {{ font-size: 1.75rem; font-weight: 600; color: #FFFFFF; margin: .45rem 0 .25rem; letter-spacing: -.02em; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.kpi .v small {{ font-size: .85rem; font-weight: 500; color: {MUTED}; margin-left: 6px; letter-spacing: 0; }}
.kpi .s {{ font-size: .76rem; color: {MUTED}; line-height: 1.4; }}

/* st.metric (sidebar, pair lookup, recommender): never clip text */
[data-testid="stMetric"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 12px 14px; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *, [data-testid="stMetricDelta"] *
{{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
[data-testid="stMetricLabel"] p {{ font-size: .76rem; color: {MUTED}; }}
[data-testid="stMetricValue"] {{ font-size: 1.55rem; font-weight: 600; color: #FFFFFF; }}
a {{ color: {ACCENT}; }}
[data-testid="stMetricDelta"] {{ font-size: .78rem; color: {MUTED} !important; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid {LINE}; }}
.stTabs button[data-baseweb="tab"] {{ padding: 10px 18px; color: {MUTED}; font-weight: 500; }}
.stTabs button[data-baseweb="tab"]:hover {{ color: {TEXT}; }}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {{ color: {ACCENT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {ACCENT}; height: 3px; border-radius: 2px; }}
.stTabs [data-baseweb="tab-border"] {{ background-color: {LINE}; }}

/* panels */
[data-testid="stPlotlyChart"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 6px; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 8px; overflow: hidden; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED}; }}
.note {{ background: {PANEL}; border: 1px solid {LINE}; border-left: 3px solid {ACCENT}; border-radius: 8px; padding: 12px 16px; color: {SOFT}; font-size: .88rem; line-height: 1.6; margin: .7rem 0 1.1rem; }}
.note .lbl {{ display: block; font-size: .64rem; letter-spacing: .13em; text-transform: uppercase; color: {MUTED}; font-weight: 600; margin-bottom: 4px; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: {PANEL}; border-right: 1px solid {LINE}; }}
span[data-baseweb="tag"] {{ background: rgba(212,87,127,.16) !important; color: {ACCENT} !important; }}
.brand {{ display: flex; gap: 11px; align-items: center; padding: 2px 0 16px; border-bottom: 1px solid {LINE}; margin-bottom: 6px; }}
.brand .mark {{ width: 32px; height: 32px; border-radius: 8px; background: linear-gradient(135deg, {ACCENT} 0%, #6B2A40 100%); flex: none; }}
.brand b {{ display: block; font-size: .95rem; color: #FFFFFF; letter-spacing: -.01em; }}
.brand span {{ font-size: .72rem; color: {MUTED}; }}
.side-h {{ font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; color: {MUTED}; font-weight: 600; margin: 20px 0 4px; }}
.team-card {{ background: {BG}; border: 1px solid {LINE}; border-radius: 10px; padding: 12px 14px; margin-top: 4px; }}
.team-card .t {{ font-size: .64rem; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 600; margin-bottom: 8px; }}
.team-card .row {{ display: flex; justify-content: space-between; gap: 10px; font-size: .78rem; padding: 3px 0; color: {TEXT}; }}
.team-card .row span:last-child {{ color: {MUTED}; font-variant-numeric: tabular-nums; }}

/* footer */
.site-foot {{ margin-top: 2.6rem; padding-top: 1.3rem; border-top: 1px solid {LINE}; }}
.site-foot .t {{ font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; color: {ACCENT}; font-weight: 600; margin-bottom: .7rem; }}
.site-foot .grid {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 1.1rem; }}
.site-foot .m {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; padding: 10px 16px; min-width: 170px; }}
.site-foot .m b {{ display: block; font-weight: 600; color: {TEXT}; font-size: .9rem; }}
.site-foot .m span {{ color: {MUTED}; font-size: .78rem; font-variant-numeric: tabular-nums; }}
.site-foot p {{ color: {MUTED}; font-size: .76rem; line-height: 1.6; margin: 0; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def show(fig, **kw):
    """Version-tolerant st.plotly_chart (width='stretch' on new Streamlit, use_container_width on older)."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None, **kw)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, **kw)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=14, r=14, t=56, b=12), colorway=PALETTE,
                      font=dict(size=12.5, color=SOFT, family="Inter, Segoe UI, system-ui, sans-serif"),
                      plot_bgcolor=PANEL, paper_bgcolor=PANEL, legend=dict(title=None, font=dict(size=11.5, color=SOFT)),
                      hoverlabel=dict(bgcolor=PANEL2, bordercolor=LINE, font=dict(color=TEXT, size=12)))
    if fig.layout.title.text:
        fig.update_layout(title_x=0.02, title_font=dict(size=15, color="#FFFFFF"))
    fig.update_xaxes(showgrid=False, linecolor=LINE, ticks="outside", tickcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor="#23262B", zeroline=False, linecolor=LINE)
    return fig


@st.cache_data(show_spinner=False)
def load_tables():
    clusters = pd.read_csv(DATA / "genre_clusters.csv")
    recs = pd.read_csv(DATA / "genre_recommendations.csv")
    results = pd.read_csv(DATA / "dashboard_model_results.csv")
    quality = json.loads((DATA / "dashboard_data_quality.json").read_text())
    hist = pd.read_csv(DATA / "genre_distance_hist.csv")
    top = pd.read_csv(DATA / "genre_top60_matrix.csv", index_col=0)
    sample = pd.read_csv(DATA / "genre_pair_sample.csv")
    meta = json.loads((DATA / "dashboard_cluster_meta.json").read_text())
    return clusters, recs, results, quality, hist, top, sample, meta


@st.cache_resource(show_spinner="Loading the 4.5 million genre-pair distances ...")
def load_matrix():
    z = np.load(DATA / "genre_distance_lowertri.npz", allow_pickle=False)
    d, genres = z["d"], [str(g) for g in z["genres"]]
    n = len(genres)
    M = np.zeros((n, n), dtype=np.float32)
    r, c = np.tril_indices(n, -1)
    M[r, c] = d; M[c, r] = d
    return M, genres, np.sort(d)


def cluster_labels(clusters):
    stop = {"music", "the", "of", "de", "la", "pop"}          # 'pop' appears in almost every cluster, so it does not describe one
    labels = {}
    for c, g in clusters.groupby("cluster"):
        words = Counter(w for name in g.genre for w in name.replace("-", " ").split() if w not in stop)
        labels[c] = f"C{c}: " + " / ".join(w for w, _ in words.most_common(3))
    return labels


def human_parts(x):
    """4,498,500 -> ('4.5', 'million'); 3000 -> ('3,000', '')."""
    x = float(x)
    for lim, word in ((1e9, "billion"), (1e6, "million"), (1e4, "thousand")):
        if abs(x) >= lim:
            return f"{x / lim:.1f}".rstrip("0").rstrip("."), word
    return f"{x:,.0f}", ""


def human(x):
    n, w = human_parts(x)
    return f"{n} {w}".strip()


fmt_dist = human


def note(text):
    text = text[:1].upper() + text[1:]
    st.markdown(f'<div class="note"><span class="lbl">Reading it</span>{html.escape(text, quote=False)}</div>', unsafe_allow_html=True)


def kpi(label, value, unit="", sub="", tip=""):
    u = f"<small>{unit}</small>" if unit else ""
    return (f'<div class="kpi" title="{html.escape(tip, quote=True)}"><div class="l">{label}</div>'
            f'<div class="v">{value}{u}</div><div class="s">{sub}</div></div>')


clusters, recs, results, quality, hist, top60, sample, meta = load_tables()
M, genres_all, sorted_d = load_matrix()
if "popularity_rank" not in clusters.columns:        # notebook export has no rank column: the file order of the genres is the popularity order
    clusters["popularity_rank"] = clusters.genre.map({g: i + 1 for i, g in enumerate(genres_all)})
labels = cluster_labels(clusters)
clusters["cluster_label"] = clusters.cluster.map(labels)
recs = recs.merge(clusters[["genre", "cluster", "cluster_label", "popularity_rank"]].rename(
    columns={"genre": "recommended_genre", "cluster": "rec_cluster", "cluster_label": "rec_cluster_label", "popularity_rank": "rec_popularity_rank"}),
    on="recommended_genre", how="left")
gidx = {g: i for i, g in enumerate(genres_all)}
res = lambda sec: results[results.section == sec].copy()


# ---------------------------------------------------------------- sidebar filters
st.sidebar.markdown(
    '<div class="brand"><div class="mark"></div><div><b>Genre Explorer</b><span>Spark · ALS · KMeans</span></div></div>'
    '<div class="side-h" style="margin-top:12px">Filters</div>', unsafe_allow_html=True)
st.sidebar.caption("Filters apply to the genre map, the rankings, the cluster table and the recommender.")
all_clusters = sorted(clusters.cluster.unique())
sel_clusters = st.sidebar.multiselect("Genre cluster (KMeans on ALS factors)", all_clusters, default=all_clusters,
                                      format_func=lambda c: labels[c])
rank_lo, rank_hi = st.sidebar.slider("Popularity rank (1 = most popular genre)", 1, 3000, (1, 3000), step=50)
view = clusters[clusters.cluster.isin(sel_clusters) & clusters.popularity_rank.between(rank_lo, rank_hi)]
st.sidebar.metric("Genres in current view", f"{len(view):,}", f"{len(view) / len(clusters):.0%} of all genres", delta_color="off")

st.sidebar.markdown('<div class="side-h">Recommender</div>', unsafe_allow_html=True)
options = view.sort_values("popularity_rank").genre.tolist() or clusters.sort_values("popularity_rank").genre.tolist()
seed = st.sidebar.selectbox("Seed genre", options, index=options.index("rock") if "rock" in options else 0,
                            help="Used by the genre map highlight, the pair lookup and the recommender.")
top_k = st.sidebar.slider("Recommendations to show (top-K)", 3, TOP_K_MAX, 10)
st.sidebar.divider()
st.sidebar.markdown(
    '<div class="team-card"><div class="t">Project team</div>'
    + "".join(f'<div class="row"><span>{n}</span><span>{i}</span></div>' for n, i in TEAM) + "</div>",
    unsafe_allow_html=True)
st.sidebar.caption("Data: *Spotify's Top 3000 Music Genres - Network* (Kaggle, georgeggcoco), derived from Glenn McDonald's Every Noise at Once.")


# ---------------------------------------------------------------- header + KPIs
final = res("8 final test")
als_row = final[final.scenario.str.startswith("ALS (rank")].iloc[0]
rec_tbl = final[final.model == "recommender"].set_index("scenario")
recall_als = rec_tbl.loc["ALS (rank 30, reg 0.01)", "recall@20"]
recall_rand = rec_tbl.loc["Baseline: random", "recall@20"]
pairs_n, pairs_w = human_parts(quality["pairs"])

st.markdown(f"""
<div class="hero">
<div class="eyebrow">Big Data Analytics &nbsp;·&nbsp; Apache Spark / PySpark</div>
<h1>Music Genre Relationship Explorer &amp; Recommender</h1>
<p>Which music genres are related? This dashboard presents a PySpark analysis of a 3,000 × 3,000 genre distance matrix:
data cleaning and reshaping, EDA, a Random Forest, an ALS matrix-factorisation recommender, genre clusters and a
genre-to-genre recommendation engine. A small distance means closely related genres.</p>
<div class="chips"><span>{len(clusters):,} genres</span><span>{human(quality['pairs'])} genre pairs</span><span>ALS recommender</span><span>KMeans clusters</span></div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="kpis">' + "".join([
    kpi("Genres", f"{len(clusters):,}", sub="ranked by popularity"),
    kpi("Genre pairs analysed", pairs_n, pairs_w, "lower triangle of the matrix"),
    kpi("ALS test RMSE", f"{als_row.test_rmse:.3f}", sub=f"{(1 - als_row.test_rmse / 1.9418):.0%} below the baseline",
        tip="Log1p scale, on genre pairs never seen in training. Baseline = predict the training mean (1.942)."),
    kpi("ALS test R²", f"{als_row.test_r2:.4f}", sub=f"{als_row.test_r2:.0%} of variance explained"),
    kpi("Recall@20", f"{recall_als:.3f}", sub=f"{recall_als / recall_rand:.0f}× a random recommender",
        tip="Share of a genre's held-out closest partners found in its top-20 list."),
    kpi("Genre clusters", f"{meta['best_k']}", sub=f"silhouette {meta['silhouette'][str(meta['best_k'])]:.2f}"),
]) + "</div>", unsafe_allow_html=True)

tab_over, tab_eda, tab_map, tab_rec, tab_model = st.tabs(
    ["Overview & data quality", "EDA", "Genre map & clusters", "Recommender", "Model results"])


# ---------------------------------------------------------------- tab 1: overview
with tab_over:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("What the data looks like")
        st.markdown(
            "- The CSV is wide (3,001 columns). Spark reshapes it into a long pair table with `posexplode`.\n"
            "- Only the lower triangle is stored, so 4.5 million cells (the upper half) are structurally empty. Distances are assumed symmetric.\n"
            "- The 3,000 diagonal zeros carry no information and are dropped. Nothing is unparsable, and every genre pair has a distance above 0.\n"
            "- The direction was verified on known pairs: `rock ↔ classic rock = 6` (close) while `pop ↔ rain ≈ 27.6 million` (far), so a small distance means related.\n"
            "- The tiny-distance tail is the useful signal for a recommender, so it is not treated as outliers to delete.")
        dq = pd.DataFrame({"Check": ["Filled cells", "Diagonal cells (dropped)", "Genre pairs (lower triangle)", "Empty cells (upper triangle)",
                                      "Unparsable cells", "Non-zero diagonal", "Skewness, raw distance", "Skewness, log1p distance"],
                           "Value": [human(quality['filled_cells']), human(quality['diagonal_cells']), human(quality['lower_triangle_cells']),
                                     human(quality['empty_cells']), human(quality['unparsable_cells']), human(quality['nonzero_diagonal']),
                                     f"{quality['skew_raw']:.3f}", f"{quality['skew_log1p']:.3f}"]})
        table(dq)
    with c2:
        st.subheader("Pipeline")
        steps = pd.DataFrame({"Phase": ["2", "2", "2", "2", "2", "3", "3", "3", "3"],
                              "Step": ["Spark load + wide→long reshape + quality report", "Leakage-safe 70/15/15 split by pair",
                                       "PySpark feature engineering", "Outlier / skew treatment (before vs after)",
                                       "Missing half of matrix (ALS, before vs after)", "Overfitting study (RF depth, ALS rank/reg)",
                                       "EDA", "Final TEST evaluation vs baselines", "KMeans + PCA clusters, example recommendations"]})
        table(steps)
        dvals = [quality["lower_triangle_cells"], quality["empty_cells"], quality["diagonal_cells"]]
        donut = go.Figure(go.Pie(labels=["Stored pairs (lower triangle)", "Structurally empty (upper triangle)", "Diagonal"], values=dvals,
                                 customdata=[human(v) for v in dvals], hole=0.62, sort=False, textinfo="none",
                                 marker=dict(colors=[ACCENT, "#3A3E45", "#D5D8DD"], line=dict(color=PANEL, width=2)),
                                 hovertemplate="%{label}<br>%{customdata} cells<extra></extra>"))
        donut.update_layout(title="Cells of the 3,000 × 3,000 matrix")
        show(style(donut, 320))


# ---------------------------------------------------------------- tab 2: EDA
with tab_eda:
    a, b = st.columns(2)
    with a:
        scale = st.radio("Distance scale", ["raw (millions)", "log1p"], horizontal=True)
        h = hist[hist.scale == scale].copy(); h["mid"] = (h.bin_left + h.bin_right) / 2
        fig = px.bar(h, x="mid", y="count", color_discrete_sequence=[PALETTE[0] if scale == "log1p" else PALETTE[2]],
                     title="Distribution of the 4.5 million genre-pair distances", labels={"mid": "distance (millions)" if scale.startswith("raw") else "log1p(distance)", "count": "pairs"})
        fig.update_yaxes(tickformat="~s")
        show(style(fig))
        st.caption("Raw distances span 1 … 37.8 million. On the log scale a long *low tail* appears: near-synonym pairs such as rock / classic rock.")
    with b:
        s = sample.copy(); s["shared words"] = s.shared_words.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
        fig = px.box(s, x="shared words", y="log_dist", color="shared words", category_orders={"shared words": ["0", "1", "2+"]},
                     color_discrete_sequence=PALETTE, title="Distance vs number of shared name words (40k random pairs)",
                     labels={"log_dist": "log1p(distance)"})
        fig.update_layout(showlegend=False); show(style(fig))
        st.caption(f"Genres that share name words are closer (correlation {sample.shared_words.corr(sample.log_dist):.2f}), but names explain only a small part of the structure.")

    st.subheader("Heatmap of the most popular genres")
    n_top = st.slider("Number of top genres", 10, 60, 30, step=5)
    sub = top60.iloc[:n_top, :n_top]
    fig = px.imshow(sub, color_continuous_scale=["#15171A", "#2E1C25", "#6E2F47", "#B14468", "#EE9DB7"], aspect="auto", labels=dict(color="log1p(distance)"))
    fig.update_layout(title=f"log1p(distance) between the {n_top} most popular genres (mirrored for display)")
    show(style(fig, 560))

    c1, c2 = st.columns(2)
    nodes = view.dropna(subset=["node_mean"])
    with c1:
        far = nodes.nlargest(10, "node_mean").sort_values("node_mean")
        fig = px.bar(far, x="node_mean", y="genre", orientation="h", color="cluster_label", color_discrete_sequence=PALETTE,
                     title="Most isolated genres (largest average distance)", labels={"node_mean": "mean log1p(distance)", "genre": ""})
        fig.update_xaxes(range=[far.node_mean.min() - 0.2, far.node_mean.max() + 0.05]); show(style(fig, 400))
    with c2:
        near = nodes.nsmallest(10, "node_mean").sort_values("node_mean", ascending=False)
        fig = px.bar(near, x="node_mean", y="genre", orientation="h", color="cluster_label", color_discrete_sequence=PALETTE,
                     title="Best-connected genres (smallest average distance)", labels={"node_mean": "mean log1p(distance)", "genre": ""})
        fig.update_xaxes(range=[near.node_mean.min() - 0.2, near.node_mean.max() + 0.05]); show(style(fig, 400))
    st.caption("Ambient / nature-sound genres (sound, water, rain …) are far from everything; regional indie and pop genres sit close to many others. Rankings respect the sidebar filters.")

    st.subheader("Pair lookup")
    p1, p2, p3 = st.columns([1, 1, 1.4])
    p1.markdown(f"**Genre A (sidebar seed):** `{seed}`")
    other = p2.selectbox("Genre B", genres_all, index=gidx.get("classic rock", 1))
    dist = float(M[gidx[seed], gidx[other]])
    if seed == other:
        p3.info("Pick two different genres.")
    else:
        pct = np.searchsorted(sorted_d, dist) / len(sorted_d)
        verdict = "closely related" if pct <= 0.02 else ("related" if pct <= 0.25 else ("distant" if pct <= 0.75 else "unrelated"))
        p3.metric(f"Distance {seed} ↔ {other}", fmt_dist(dist), f"closer than {1 - pct:.1%} of all pairs · {verdict}", delta_color="off")


# ---------------------------------------------------------------- tab 3: map
with tab_map:
    st.subheader("Genre map: PCA of the ALS genre factors, coloured by KMeans cluster")
    st.caption(f"k = {meta['best_k']} chosen by the best silhouette score. The first two principal components explain {sum(meta['pca_explained_variance']):.0%} of the factor variance, "
               "so the map is a rough picture. Hover for genre names; use the sidebar to filter clusters and popularity.")
    show_all = st.checkbox("Also draw genres outside the current filters (greyed out)", value=False)
    fig = go.Figure()
    if show_all:
        rest = clusters.drop(view.index)
        fig.add_trace(go.Scattergl(x=rest.pca1, y=rest.pca2, mode="markers", marker=dict(size=4, color="#3A3E45"), name="filtered out", hoverinfo="skip"))
    for i, c in enumerate(sorted(view.cluster.unique())):
        g = view[view.cluster == c]
        fig.add_trace(go.Scattergl(x=g.pca1, y=g.pca2, mode="markers", name=labels[c], marker=dict(size=6, color=PALETTE[c % len(PALETTE)], opacity=0.75),
                                   text=g.genre, customdata=g.popularity_rank, hovertemplate="<b>%{text}</b><br>popularity rank %{customdata}<extra>" + labels[c] + "</extra>"))
    seed_rec = recs[recs.genre == seed].head(top_k)
    pts = clusters[clusters.genre.isin(seed_rec.recommended_genre)]
    fig.add_trace(go.Scatter(x=pts.pca1, y=pts.pca2, mode="markers+text", text=pts.genre, textposition="top center", textfont=dict(size=10, color=INK),
                             marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(width=2, color="#F2F2F3")), name=f"top-{top_k} for '{seed}'", hoverinfo="skip"))
    sd = clusters[clusters.genre == seed]
    fig.add_trace(go.Scatter(x=sd.pca1, y=sd.pca2, mode="markers+text", text=[seed], textposition="bottom center",
                             marker=dict(size=16, color="#FFFFFF", symbol="star", line=dict(width=1.5, color=INK)), name="seed genre"))
    fig.update_layout(xaxis_title="PCA 1", yaxis_title="PCA 2")
    show(style(fig, 620))

    st.subheader("Cluster summary (current view)")
    STOP = {"music", "the", "of", "de", "la"}
    rows = []
    for c, g in view.groupby("cluster"):
        words = Counter(w for name in g.genre for w in name.replace("-", " ").split() if w not in STOP)
        rows.append({"Cluster": labels[c], "Genres": len(g), "Top name words": ", ".join(w for w, _ in words.most_common(6)),
                     "Most popular genres": ", ".join(g.sort_values("popularity_rank").genre.head(4)), "Avg distance to all genres (log1p)": round(g.node_mean.mean(), 2)})
    table(pd.DataFrame(rows))


# ---------------------------------------------------------------- tab 4: recommender
with tab_rec:
    st.subheader(f"Genres related to “{seed}”")
    c0 = clusters[clusters.genre == seed].iloc[0]
    st.caption(f"{seed} · popularity rank {int(c0.popularity_rank)} · {labels[c0.cluster]}")
    only_view = st.checkbox("Only recommend genres inside the current sidebar filters", value=False)
    R = recs[recs.genre == seed]
    if only_view:
        R = R[R.recommended_genre.isin(view.genre)]
    R = R.head(top_k).copy()
    if R.empty:
        st.warning("None of this genre's top-20 recommendations fall inside the current filters.")
    else:
        R["observed distance"] = [M[gidx[seed], gidx[g]] for g in R.recommended_genre]
        R["observed percentile"] = [np.searchsorted(sorted_d, v) / len(sorted_d) for v in R["observed distance"]]
        left, right = st.columns([1.2, 1])
        with left:
            out = R[["rank", "recommended_genre", "rec_cluster_label", "predicted_log_dist", "observed distance"]].rename(columns={
                "recommended_genre": "Recommended genre", "rec_cluster_label": "Cluster", "predicted_log_dist": "Predicted log1p distance", "observed distance": "Observed distance"})
            out["Predicted log1p distance"] = out["Predicted log1p distance"].round(2); out["Observed distance"] = out["Observed distance"].map(fmt_dist)
            table(out)
        with right:
            fig = px.bar(R.sort_values("predicted_log_dist", ascending=False), x="predicted_log_dist", y="recommended_genre", orientation="h",
                         color="rec_cluster_label", color_discrete_sequence=PALETTE, labels={"predicted_log_dist": "predicted log1p(distance)", "recommended_genre": ""},
                         title="Smaller bar = closer relationship")
            show(style(fig, 420))
        # honest check against the real data
        real = np.argsort(M[gidx[seed]] + np.where(np.arange(len(genres_all)) == gidx[seed], np.inf, 0))[:top_k]
        real_names = [genres_all[j] for j in real]
        overlap = len(set(real_names) & set(R.recommended_genre))
        m1, m2 = st.columns(2)
        m1.metric("Overlap with the truly closest genres", f"{overlap} / {len(R)}", help="The matrix stores every pair, so the real nearest neighbours are known. ALS predicts them from the training pairs only.")
        with m2:
            st.markdown("**Truly closest genres (from the data):** " + ", ".join(real_names))

    st.subheader("How good is the recommender? (held-out test pairs)")
    rt = rec_tbl.reset_index().rename(columns={"scenario": "Recommender"})
    long = rt.melt(id_vars="Recommender", value_vars=["recall@20", "precision@20", "hit_rate@20"], var_name="metric", value_name="score")
    fig = px.bar(long, x="metric", y="score", color="Recommender", barmode="group", color_discrete_sequence=[PALETTE[0], "#4A4F58", PALETTE[2]], text_auto=".3f")
    fig.update_layout(title="ALS vs random and 'popular hubs' baselines"); show(style(fig, 360))


# ---------------------------------------------------------------- tab 5: models
with tab_model:
    section = st.radio("Experiment", ["Outliers & skew", "Missing half of the matrix", "Overfitting study", "Final TEST results"], horizontal=True)
    if section == "Outliers & skew":
        d = res("4 outliers")
        fig = px.bar(d, x="scenario", y="rmse", color="model", barmode="group", color_discrete_sequence=[PALETTE[0], PALETTE[1]], text_auto=".2f",
                     labels={"rmse": "validation RMSE (log1p scale)", "scenario": ""}, title="Target treatment: validation RMSE (lower is better)")
        show(style(fig))
        st.dataframe(d[["scenario", "model", "rmse", "mae", "r2", "fit_seconds"]].round(4), hide_index=True)
        note("the log1p target cuts the Linear Regression error from 2.46 to 1.73 and lifts R² from −0.67 to 0.18. Clipping with IQR fences barely helps, "
                    "and on the log scale it would only remove the near-synonym pairs that carry the signal, so no rows are deleted.")
    elif section == "Missing half of the matrix":
        d = res("5 missing values"); d["recall@20"] = d["recall@20"].astype(float)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(d.dropna(subset=["rmse"]), x="scenario", y="rmse", color_discrete_sequence=[PALETTE[1]], text_auto=".3f", title="Validation RMSE (lower is better)", labels={"scenario": ""})
            show(style(fig))
        with c2:
            fig = px.bar(d, x="scenario", y="recall@20", color_discrete_sequence=[PALETTE[2]], text_auto=".3f", title="recall@20 of closely related partners (higher is better)", labels={"scenario": ""})
            show(style(fig))
        st.dataframe(d[["scenario", "ratings_used", "rmse", "r2", "recall@20", "precision@20", "hit_rate@20"]], hide_index=True)
        note("mirroring the stored half (symmetry) gives the best RMSE and recall; filling the empty half with 0 tells the model that every genre is identical to every other and ruins it (R² < 0).")
    elif section == "Overfitting study":
        c1, c2 = st.columns(2)
        rf = res("6 overfitting RF"); rf["depth"] = rf.scenario.str.split().str[1].astype(int)
        with c1:
            fig = go.Figure()
            fig.add_scatter(x=rf.depth, y=rf.train_rmse, name="train", mode="lines+markers", line=dict(color=PALETTE[0]))
            fig.add_scatter(x=rf.depth, y=rf.val_rmse, name="validation", mode="lines+markers", line=dict(color=PALETTE[1]))
            fig.update_layout(title="Random Forest: error vs tree depth", xaxis_title="max depth", yaxis_title="RMSE (log1p)")
            show(style(fig))
        als = res("6 overfitting ALS")
        with c2:
            a = als.melt(id_vars="scenario", value_vars=["train_rmse", "val_rmse"], var_name="set", value_name="RMSE")
            fig = px.bar(a, x="scenario", y="RMSE", color="set", barmode="group", color_discrete_sequence=[PALETTE[0], PALETTE[1]], title="ALS: error by rank and regularisation", labels={"scenario": ""})
            show(style(fig))
        gap = pd.concat([rf.assign(gap=rf.val_rmse - rf.train_rmse)[["scenario", "train_rmse", "val_rmse", "gap"]],
                         als.assign(gap=als.val_rmse - als.train_rmse)[["scenario", "train_rmse", "val_rmse", "gap"]].assign(scenario=lambda x: "ALS " + x.scenario)])
        st.dataframe(gap.round(4), hide_index=True)
        note("the Random Forest keeps improving on validation up to depth 16 but its train/validation gap grows to 0.37 (clear overfitting). "
                    "ALS with rank 30 and a small regulariser has a small gap (0.04) and the best validation error; a large regulariser (1.0) underfits.")
    else:
        d = final[final.model != "recommender"].copy()
        d["model"] = d.scenario
        fig = px.bar(d, x="model", y="test_rmse", color_discrete_sequence=[PALETTE[0]], text_auto=".3f", title="TEST RMSE on pairs the models never saw (lower is better)", labels={"model": "", "test_rmse": "test RMSE (log1p)"})
        show(style(fig))
        d["generalisation gap (test − train)"] = d.test_rmse - d.train_rmse
        st.dataframe(d[["model", "train_rmse", "val_rmse", "test_rmse", "test_r2", "generalisation gap (test − train)"]].round(4), hide_index=True)
        note("ALS explains 94 % of the variance on the untouched test pairs (R² 0.9365) against 31 % for the name-and-popularity Random Forest, with a generalisation gap of only 0.05.")

st.markdown(
    '<div class="site-foot"><div class="t">Project team</div><div class="grid">'
    + "".join(f'<div class="m"><b>{n}</b><span>{i}</span></div>' for n, i in TEAM)
    + "</div><p>Music Recommendation Platform · Big Data Analytics · Apache Spark / PySpark. "
      "All metrics are on the log1p(distance) scale and on pairs held out from training. "
      "Dataset: Spotify's Top 3000 Music Genres - Network (Kaggle, georgeggcoco), based on Every Noise at Once by Glenn McDonald.</p></div>",
    unsafe_allow_html=True)
