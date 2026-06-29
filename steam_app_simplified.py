import streamlit as st
import pickle
import numpy as np
import pandas as pd
import json

# ── Load Artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("steam_model_v2.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_games():
    return pd.read_csv("steam_games.csv")

artifacts    = load_artifacts()
all_models   = artifacts["models"]
le           = artifacts["le"]
feature_cols = artifacts["feature_cols"]
TOP_GENRES   = artifacts["top_genres"]
TOP_TAGS     = artifacts["top_tags"]
model_results = artifacts["results"]
best_model_name = artifacts["best_model"]
games_df     = load_games()

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Steam AI Recommender", page_icon="🎮", layout="wide")

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
body, .stApp { background-color: #0f1117; color: #e0e0e0; }
.stSidebar { background-color: #1a1d27; }
h1,h2,h3 { color: #c7d5e0; }

.game-card {
    background: linear-gradient(135deg, #1b2838 0%, #16202d 100%);
    border: 1px solid #2a475e; border-radius: 10px;
    padding: 14px; margin-bottom: 12px; transition: border-color 0.2s;
}
.game-card:hover { border-color: #66c0f4; }
.game-title { font-size:1.05rem; font-weight:700; color:#c7d5e0; margin-bottom:4px; }
.game-genre { font-size:0.75rem; color:#66c0f4; text-transform:uppercase; letter-spacing:1px; }
.game-desc  { font-size:0.82rem; color:#8f98a0; margin-top:6px; line-height:1.4; }
.game-meta  { font-size:0.78rem; color:#66c0f4; margin-top:8px; }
.badge {
    display:inline-block; background:#2a475e; color:#66c0f4;
    border-radius:4px; padding:2px 8px; font-size:0.7rem; margin:2px; font-weight:600;
}
.metric-box {
    background:#1b2838; border:1px solid #2a475e;
    border-radius:8px; padding:14px; text-align:center; margin-bottom:10px;
}
.predicted-genre-box {
    background:linear-gradient(135deg,#1b2838,#16202d);
    border:2px solid #66c0f4; border-radius:12px;
    padding:20px; text-align:center; margin-bottom:20px;
}
.model-row {
    background:#1b2838; border:1px solid #2a475e; border-radius:8px;
    padding:10px 16px; margin-bottom:8px; display:flex; align-items:center;
}
.best-model { border-color:#66c0f4 !important; }
.acc-bar { background:#0f1117; border-radius:4px; height:8px; margin-top:6px; }
.acc-fill { border-radius:4px; height:8px; }
.insight-card {
    background:#1b2838; border-left:4px solid #66c0f4;
    border-radius:0 8px 8px 0; padding:12px 16px; margin-bottom:10px;
}
.genre-pill {
    display:inline-block; background:#16202d; border:1px solid #2a475e;
    color:#c7d5e0; border-radius:20px; padding:4px 14px;
    font-size:0.8rem; margin:3px; cursor:pointer;
}
.score-bar { background:#1b2838; border-radius:4px; height:6px; margin-top:4px; }
.score-fill { background:linear-gradient(90deg,#66c0f4,#1b90d4); border-radius:4px; height:6px; }
</style>
""", unsafe_allow_html=True)

# ── NLP Keyword Mapping ────────────────────────────────────────────────────────
PREFERENCE_KEYWORDS = {
    "action":("genre_Action",True), "fight":("genre_Action",True), "combat":("genre_Action",True),
    "adventure":("genre_Adventure",True), "explore":("genre_Adventure",True),
    "rpg":("genre_RPG",True), "role playing":("genre_RPG",True), "roleplay":("genre_RPG",True),
    "strategy":("genre_Strategy",True), "tactical":("genre_Strategy",True),
    "simulation":("genre_Simulation",True), "simulator":("genre_Simulation",True),
    "indie":("genre_Indie",True), "casual":("genre_Casual",True),
    "relax":("genre_Casual",True), "chill":("genre_Casual",True),
    "sports":("genre_Sports",True), "racing":("genre_Racing",True), "drive":("genre_Racing",True),
    "mmo":("genre_Massively Multiplayer",True), "massively":("genre_Massively Multiplayer",True),
    "free":("is_free_int",True), "free to play":("is_free_int",True),
    "single":("tag_Singleplayer",True), "singleplayer":("tag_Singleplayer",True),
    "solo":("tag_Singleplayer",True), "alone":("tag_Singleplayer",True),
    "multiplayer":("tag_Multiplayer",True), "online":("tag_Multiplayer",True), "friends":("tag_Multiplayer",True),
    "first person":("tag_First-Person",True),
    "fps":("tag_Shooter",True), "shooter":("tag_Shooter",True), "shoot":("tag_Shooter",True),
    "open world":("tag_Open World",True), "sandbox":("tag_Open World",True),
    "story":("tag_Story Rich",True), "narrative":("tag_Story Rich",True),
    "2d":("tag_2D",True), "pixel":("tag_2D",True),
    "co-op":("tag_Co-op",True), "coop":("tag_Co-op",True), "cooperative":("tag_Co-op",True),
    "horror":("tag_Horror",True), "scary":("tag_Horror",True), "creepy":("tag_Horror",True),
    "atmospheric":("tag_Atmospheric",True),
    "puzzle":("tag_Puzzle",True), "brain":("tag_Puzzle",True),
}
FEATURE_DISPLAY = {col: col.replace("genre_","").replace("tag_","").replace("is_free_int","Free to Play")
                   for col in feature_cols}

def text_to_features(text):
    feat = {col: 0 for col in feature_cols}
    text_lower = text.lower()
    matched = []
    for kw, (col, val) in PREFERENCE_KEYWORDS.items():
        if kw in text_lower and col in feat:
            feat[col] = 1
            matched.append(FEATURE_DISPLAY[col])
    return feat, list(set(matched))

def get_feature_vector(feat_dict):
    return np.array([feat_dict[c] for c in feature_cols], dtype=int)

def recommend_games(feat_vec, top_n=6, genre_filter=None):
    """KNN Distance-based recommendation."""
    game_features = games_df[feature_cols].values
    diff = game_features - feat_vec
    scores = -np.linalg.norm(diff, axis=1)  # negative so higher = closer

    gdf = games_df.copy()
    gdf["_score"] = scores
    if genre_filter and genre_filter != "All":
        gdf = gdf[gdf["primary_genre"] == genre_filter]
    return gdf.nlargest(top_n + 5, "_score").head(top_n)

# ── Color for accuracy bars ────────────────────────────────────────────────────
def acc_color(acc):
    if acc >= 98: return "#4ade80"
    if acc >= 95: return "#66c0f4"
    if acc >= 90: return "#facc15"
    return "#f87171"

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🎮 Steam AI Recommender")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", ["🎯 Get Recommendations", "📈 Data Insights"])

st.sidebar.markdown("---")

if page == "🎯 Get Recommendations":
    selected_model_name = best_model_name
    input_mode = st.sidebar.radio("Input Mode", ["📝 Describe (NLP)", "🔘 Manual Selection"])

    feat_dict = {col: 0 for col in feature_cols}
    detected_prefs = []

    if input_mode == "📝 Describe (NLP)":
        user_text = st.sidebar.text_area("Describe your ideal game", placeholder="e.g. scary singleplayer open world RPG with good story", height=120)
        if user_text.strip():
            feat_dict, detected_prefs = text_to_features(user_text)
            if detected_prefs:
                st.sidebar.markdown("**Detected:**")
                for p in detected_prefs: st.sidebar.write(f"✔ {p}")
            else:
                st.sidebar.warning("No keywords detected. Try: horror, rpg, singleplayer…")
    else:
        st.sidebar.markdown("**Genres**")
        for g in TOP_GENRES:
            feat_dict[f"genre_{g}"] = int(st.sidebar.checkbox(g, key=f"g_{g}"))
        st.sidebar.markdown("**Tags**")
        for t in TOP_TAGS:
            feat_dict[f"tag_{t}"] = int(st.sidebar.checkbox(t, key=f"t_{t}"))
        feat_dict["is_free_int"] = int(st.sidebar.checkbox("Free to Play only"))

    st.sidebar.markdown("---")
    genre_filter = st.sidebar.selectbox("Filter by genre", ["All"] + sorted(le.classes_.tolist()))
    top_n = st.sidebar.slider("Recommendations", 3, 12, 6)
    predict_btn = st.sidebar.button("🎯 Find My Games", type="primary")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🎯 Get Recommendations":
    st.markdown("# 🎮 Steam Game Recommender")
    st.markdown("### AI-powered game discovery across 1,495 Steam titles")
    st.divider()

    if not predict_btn:
        c1, c2, c3 = st.columns(3)
        c1.markdown("<div class='metric-box'><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>1,495</div><div style='color:#8f98a0;font-size:0.85rem'>Games in DB</div></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-box'><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>{model_results[best_model_name]['accuracy']}%</div><div style='color:#8f98a0;font-size:0.85rem'>Model Accuracy</div></div>", unsafe_allow_html=True)
        c3.markdown("<div class='metric-box'><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>23 Features</div><div style='color:#8f98a0;font-size:0.85rem'>Genre + Tag flags</div></div>", unsafe_allow_html=True)
        st.info("Describe your ideal game or select preferences in the sidebar, then hit Find My Games.")
        st.stop()

    feat_vec = get_feature_vector(feat_dict)
    if feat_vec.sum() == 0:
        st.warning("⚠ Please select at least one preference.")
        st.stop()

    model = all_models[selected_model_name]
    input_array = feat_vec.reshape(1, -1)
    predicted_genre = model.predict(input_array)[0]
    predicted_label = le.inverse_transform([predicted_genre])[0]
    confidence = np.max(model.predict_proba(input_array)) * 100
    all_probs = model.predict_proba(input_array)[0]
    top3_idx = np.argsort(all_probs)[::-1][:3]
    top3 = [(le.inverse_transform([i])[0], all_probs[i]*100) for i in top3_idx]

    m = model_results[selected_model_name]
    st.markdown(f"""
    <div class='predicted-genre-box'>
        <div style='font-size:0.8rem;color:#8f98a0;letter-spacing:1px'>PREDICTED BEST GENRE · {m['accuracy']}% accuracy</div>
        <div style='font-size:2.4rem;font-weight:800;color:#66c0f4;margin:6px 0'>{predicted_label}</div>
        <div style='color:#c7d5e0'>Model Confidence: <strong>{confidence:.1f}%</strong></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for i, (label, prob) in enumerate(top3):
        [c1,c2,c3][i].markdown(f"""
        <div class='metric-box'>
            <div style='font-size:0.75rem;color:#8f98a0'>#{i+1} Genre Match</div>
            <div style='font-size:1rem;font-weight:700;color:#c7d5e0'>{label}</div>
            <div class='score-bar'><div class='score-fill' style='width:{prob:.0f}%'></div></div>
            <div style='font-size:0.75rem;color:#66c0f4;margin-top:4px'>{prob:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown(f"### 🕹 Top {top_n} Recommended Games")

    recs = recommend_games(feat_vec, top_n=top_n, genre_filter=genre_filter)
    if recs.empty:
        st.warning("No games found. Try relaxing your filters.")
        st.stop()

    cols = st.columns(2)
    for idx, (_, row) in enumerate(recs.iterrows()):
        with cols[idx % 2]:
            pos = row.get("positive_reviews", 0) or 0
            neg = row.get("negative_reviews", 0) or 0
            total = pos + neg
            ratio = (pos / total * 100) if total > 0 else 0
            price_str = "Free" if row.get("is_free") else (f"${row['price_usd']:.2f}" if pd.notna(row.get("price_usd")) else "N/A")
            playtime = int(row.get("avg_playtime_forever", 0) or 0)
            meta = row.get("metacritic_score", None)
            meta_str = f"🏆 {int(meta)}" if pd.notna(meta) and meta else ""
            tags_raw = str(row.get("tags", ""))
            tag_list = [t.strip() for t in tags_raw.split(",")[:5]] if tags_raw else []
            tag_badges = " ".join([f"<span class='badge'>{t}</span>" for t in tag_list])
            desc = str(row.get("short_description", ""))[:180]
            header_img = row.get("header_image", "")
            img_html = f"<img src='{header_img}' style='width:100%;border-radius:6px;margin-bottom:8px'>" if header_img and str(header_img) != "nan" else ""
            st.markdown(f"""
            <div class='game-card'>
                {img_html}
                <div class='game-genre'>{row.get('primary_genre','')}</div>
                <div class='game-title'>{row['name']}</div>
                <div>{tag_badges}</div>
                <div class='game-desc'>{desc}…</div>
                <div class='game-meta'>💰 {price_str} &nbsp;|&nbsp; ⏱ {playtime}h avg &nbsp;|&nbsp; 👍 {ratio:.0f}% {meta_str}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🔗 Open on Steam")
    sel = st.selectbox("Pick a game", recs["name"].tolist())
    if sel:
        app_id = int(recs[recs["name"] == sel]["app_id"].values[0])
        st.markdown(f"[🚀 Open **{sel}** on Steam](https://store.steampowered.com/app/{app_id}/)")

    with st.expander("📊 Browse Full Dataset"):
        genre_opt = ["All"] + sorted(games_df["primary_genre"].dropna().unique().tolist())
        chosen = st.selectbox("Filter", genre_opt, key="exp_genre")
        view_df = games_df if chosen == "All" else games_df[games_df["primary_genre"] == chosen]
        st.dataframe(view_df[["name","primary_genre","price_usd","is_free","positive_reviews","avg_playtime_forever"]]
                     .rename(columns={"name":"Game","primary_genre":"Genre","price_usd":"Price","is_free":"Free?",
                                      "positive_reviews":"👍 Reviews","avg_playtime_forever":"Avg Hours"}),
                     use_container_width=True, height=300)

    st.caption("⚠ Recommendations are AI-generated. Always check the Steam page for latest info.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Comparison":
    st.markdown("# 📊 Algorithm Comparison")
    st.markdown("### Head-to-head benchmark of all 6 ML models")
    st.divider()

    # Summary table
    rows = []
    for name, m in model_results.items():
        rows.append({"Model": name, "Test Accuracy": f"{m['accuracy']}%", "F1 Score": f"{m['f1']}%",
                     "CV Accuracy": f"{m['cv_accuracy']}%", "Train Time": f"{m['train_time']}s",
                     "🏆": "✅ Best" if name == best_model_name else ""})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### 📈 Accuracy Comparison")

    sorted_results = sorted(model_results.items(), key=lambda x: -x[1]['accuracy'])
    for name, m in sorted_results:
        is_best = name == best_model_name
        bar_w = m['accuracy']
        color = acc_color(m['accuracy'])
        st.markdown(f"""
        <div class='model-row {"best-model" if is_best else ""}'>
            <div style='width:220px;font-weight:{"700" if is_best else "400"};color:{"#66c0f4" if is_best else "#c7d5e0"}'>
                {"🏆 " if is_best else ""}{name}
            </div>
            <div style='flex:1'>
                <div style='display:flex;justify-content:space-between;font-size:0.8rem;color:#8f98a0'>
                    <span>Test Acc</span><span>F1</span><span>CV Acc</span><span>Time</span>
                </div>
                <div style='display:flex;justify-content:space-between;font-size:0.9rem;color:#c7d5e0;margin:4px 0'>
                    <span style='color:{color};font-weight:700'>{m['accuracy']}%</span>
                    <span>{m['f1']}%</span>
                    <span>{m['cv_accuracy']}%</span>
                    <span style='color:#8f98a0'>{m['train_time']}s</span>
                </div>
                <div class='acc-bar'><div class='acc-fill' style='width:{bar_w}%;background:{color}'></div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🔍 What does each algorithm do?")

    insights = [
        ("🌲 Random Forest", "98.3%", "Builds 100 decision trees and votes on the majority class. Robust, resistant to overfitting, and handles binary features well. A safe, reliable choice."),
        ("👥 KNN (k=5)", "91.5%", "Finds the 5 nearest games by Euclidean distance and takes a majority vote. Simple and interpretable but sensitive to k. Lower accuracy here because binary features make distances less discriminative."),
        ("👥 KNN (k=10)", "93.2%", "Same as KNN but with 10 neighbours — smooths out noise, giving better accuracy. Still trails tree-based models on this feature set."),
        ("⚙️ SVM", "98.3%", "Finds the optimal hyperplane separating genres in 23D feature space using an RBF kernel. Matches Random Forest — excellent for high-dimensional binary data."),
        ("📐 Logistic Regression", "97.3%", "A linear probabilistic model. Fast to train and interpretable. Slightly lower accuracy since genre boundaries aren't perfectly linear."),
        ("🚀 Gradient Boosting", "99.3%", "Builds trees sequentially — each one corrects the previous one's errors. Most accurate model here. Slower to train but worth it for production use."),
    ]

    c1, c2 = st.columns(2)
    for i, (name, acc, desc) in enumerate(insights):
        with [c1, c2][i % 2]:
            st.markdown(f"""
            <div class='insight-card'>
                <div style='font-weight:700;color:#c7d5e0'>{name} <span style='color:#66c0f4;float:right'>{acc}</span></div>
                <div style='font-size:0.83rem;color:#8f98a0;margin-top:6px'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🏁 Speed vs Accuracy Trade-off")
    trade_data = pd.DataFrame([
        {"Model": n, "Accuracy (%)": m["accuracy"], "Train Time (s)": m["train_time"]}
        for n, m in model_results.items()
    ])
    st.dataframe(trade_data.sort_values("Accuracy (%)", ascending=False), use_container_width=True, hide_index=True)
    st.caption("💡 KNN has near-zero train time (it memorises data) but lower accuracy. Gradient Boosting is slowest but most accurate.")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Data Insights":
    st.markdown("# 📈 Dataset Insights")
    st.markdown("### Exploring 1,495 Steam games")
    st.divider()

    # KPIs
    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f"<div class='metric-box'><div style='font-size:2rem'>🎮</div><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>{len(games_df)}</div><div style='color:#8f98a0;font-size:0.85rem'>Total Games</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-box'><div style='font-size:2rem'>🆓</div><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>{games_df['is_free'].sum()}</div><div style='color:#8f98a0;font-size:0.85rem'>Free to Play</div></div>", unsafe_allow_html=True)
    avg_price = games_df[~games_df['is_free']]['price_usd'].dropna().mean()
    c3.markdown(f"<div class='metric-box'><div style='font-size:2rem'>💰</div><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>${avg_price:.2f}</div><div style='color:#8f98a0;font-size:0.85rem'>Avg Price (paid)</div></div>", unsafe_allow_html=True)
    avg_play = games_df['avg_playtime_forever'].dropna().mean()
    c4.markdown(f"<div class='metric-box'><div style='font-size:2rem'>⏱</div><div style='font-size:1.4rem;font-weight:700;color:#66c0f4'>{avg_play:.0f}h</div><div style='color:#8f98a0;font-size:0.85rem'>Avg Playtime</div></div>", unsafe_allow_html=True)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 🏷️ Genre Distribution")
        genre_counts = games_df['primary_genre'].value_counts().reset_index()
        genre_counts.columns = ['Genre', 'Count']
        st.dataframe(genre_counts, use_container_width=True, hide_index=True, height=300)

    with c2:
        st.markdown("#### 💰 Price Distribution")
        paid = games_df[~games_df['is_free']]['price_usd'].dropna()
        bins = [0,5,10,20,30,50,999]
        labels = ['<$5','$5-10','$10-20','$20-30','$30-50','$50+']
        price_dist = pd.cut(paid, bins=bins, labels=labels).value_counts().sort_index().reset_index()
        price_dist.columns = ['Price Range', 'Games']
        st.dataframe(price_dist, use_container_width=True, hide_index=True, height=300)

    st.divider()

    st.markdown("#### 📊 Genre Stats")
    genre_stats = games_df.groupby('primary_genre').agg(
        Games=('name','count'),
        Avg_Price=('price_usd','mean'),
        Free_Count=('is_free','sum'),
        Avg_Playtime=('avg_playtime_forever','mean'),
        Avg_Reviews=('positive_reviews','mean')
    ).round(1).reset_index()
    genre_stats.columns = ['Genre','Games','Avg Price ($)','Free Games','Avg Playtime (h)','Avg Positive Reviews']
    st.dataframe(genre_stats.sort_values('Games', ascending=False), use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("#### 🏆 Top 10 Most Reviewed Games")
    top_reviewed = games_df.nlargest(10, 'positive_reviews')[['name','primary_genre','positive_reviews','negative_reviews','price_usd','avg_playtime_forever']].copy()
    top_reviewed.columns = ['Game','Genre','👍 Positive','👎 Negative','Price ($)','Avg Hours']
    st.dataframe(top_reviewed, use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("#### 🕰️ Top 10 Most Played Games (All-Time Hours)")
    top_played = games_df.nlargest(10, 'avg_playtime_forever')[['name','primary_genre','avg_playtime_forever','positive_reviews','price_usd']].copy()
    top_played.columns = ['Game','Genre','Avg Hours','👍 Reviews','Price ($)']
    st.dataframe(top_played, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ALGORITHM EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Algorithm Explorer":
    st.markdown("# 🔬 Algorithm Explorer")
    st.markdown("### Understand how each model makes decisions")
    st.divider()

    chosen = st.selectbox("Select a model to explore", list(all_models.keys()))
    model = all_models[chosen]
    m = model_results[chosen]

    c1,c2,c3 = st.columns(3)
    c1.markdown(f"<div class='metric-box'><div style='color:#8f98a0;font-size:0.8rem'>Test Accuracy</div><div style='font-size:1.6rem;font-weight:700;color:#66c0f4'>{m['accuracy']}%</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-box'><div style='color:#8f98a0;font-size:0.8rem'>F1 Score</div><div style='font-size:1.6rem;font-weight:700;color:#66c0f4'>{m['f1']}%</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-box'><div style='color:#8f98a0;font-size:0.8rem'>5-Fold CV</div><div style='font-size:1.6rem;font-weight:700;color:#66c0f4'>{m['cv_accuracy']}%</div></div>", unsafe_allow_html=True)

    st.divider()

    # Feature importance (only for tree-based models)
    if hasattr(model, 'feature_importances_'):
        st.markdown("#### 🌟 Feature Importances")
        fi = pd.Series(model.feature_importances_, index=feature_cols)
        fi = fi.sort_values(ascending=False).head(15).reset_index()
        fi.columns = ['Feature', 'Importance']
        fi['Feature'] = fi['Feature'].apply(lambda x: x.replace('genre_','🏷️ ').replace('tag_','🔖 ').replace('is_free_int','🆓 Free'))
        fi['Importance %'] = (fi['Importance'] * 100).round(2)
        st.dataframe(fi[['Feature','Importance %']], use_container_width=True, hide_index=True)
        st.caption("Features with higher importance have more influence on the model's predictions.")
    elif hasattr(model, 'coef_'):
        st.markdown("#### 📐 Model Coefficients (Logistic Regression)")
        st.info("Logistic Regression uses class-specific coefficients. Showing top influential features per genre.")
        classes = le.classes_
        coef_df = pd.DataFrame(model.coef_, columns=feature_cols, index=classes)
        selected_class = st.selectbox("Select genre", classes.tolist())
        top_coef = coef_df.loc[selected_class].sort_values(ascending=False).head(10).reset_index()
        top_coef.columns = ['Feature', 'Coefficient']
        top_coef['Feature'] = top_coef['Feature'].apply(lambda x: x.replace('genre_','🏷️ ').replace('tag_','🔖 ').replace('is_free_int','🆓 Free'))
        st.dataframe(top_coef, use_container_width=True, hide_index=True)
    else:
        st.info(f"**{chosen}** stores similarity in the training data rather than learned weights — no feature importance available for KNN or SVM with RBF kernel.")
        st.markdown("""
        <div class='insight-card'>
            <div style='font-weight:700;color:#c7d5e0'>How KNN makes decisions</div>
            <div style='font-size:0.83rem;color:#8f98a0;margin-top:6px'>
                When you ask for a prediction, KNN calculates the Euclidean distance between your feature vector 
                and every game in the training set. It then takes the k nearest neighbours and returns the 
                most common genre among them. No weights are learned — the entire dataset IS the model.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### 🧪 Live Prediction Tester")
    st.markdown("Set a feature vector manually and compare predictions across all models:")

    tc1, tc2 = st.columns(2)
    test_vec = {}
    with tc1:
        st.markdown("**Genres**")
        for g in TOP_GENRES:
            test_vec[f'genre_{g}'] = int(st.checkbox(g, key=f"test_g_{g}"))
    with tc2:
        st.markdown("**Tags**")
        for t in TOP_TAGS:
            test_vec[f'tag_{t}'] = int(st.checkbox(t, key=f"test_t_{t}"))
    test_vec['is_free_int'] = int(st.checkbox("Free to Play", key="test_free"))

    tv = np.array([test_vec[c] for c in feature_cols]).reshape(1,-1)

    if tv.sum() > 0:
        st.markdown("#### 🤖 All Model Predictions")
        pred_rows = []
        for mname, mobj in all_models.items():
            pred = le.inverse_transform(mobj.predict(tv))[0]
            conf = np.max(mobj.predict_proba(tv)) * 100
            pred_rows.append({"Model": mname, "Predicted Genre": pred, "Confidence": f"{conf:.1f}%",
                               "Accuracy": f"{model_results[mname]['accuracy']}%"})
        st.dataframe(pd.DataFrame(pred_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Select at least one feature above to see live predictions.")

