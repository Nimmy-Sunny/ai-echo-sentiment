# ============================================================
# AI Echo — Sentiment Analysis Project
# Phase 5: Streamlit Dashboard
# ============================================================

# ── Install (run once in terminal) ──────────────────────────
# pip install streamlit plotly wordcloud joblib

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from collections import Counter
import joblib
import warnings
warnings.filterwarnings("ignore")

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Echo — Sentiment Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #f8f9fc;
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #e8eaf0;
    text-align: center;
}
.metric-value { font-size: 2rem; font-weight: 700; }
.metric-label { font-size: 0.85rem; color: #666; margin-top: 4px; }
.pos { color: #1D9E75; }
.neu { color: #BA7517; }
.neg { color: #E24B4A; }
.section-title {
    font-size: 1.1rem; font-weight: 600;
    border-left: 4px solid #7F77DD;
    padding-left: 10px; margin: 20px 0 12px;
}
</style>
""", unsafe_allow_html=True)

# ── Colors ───────────────────────────────────────────────────
POS = "#1D9E75"
NEU = "#BA7517"
NEG = "#E24B4A"
ACC = "#7F77DD"
SENT_COLORS = {"Positive": POS, "Neutral": NEU, "Negative": NEG}

# ── Load data & model ────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("preprocessed_reviews.csv")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["year_month"] = df["date"].dt.to_period("M").astype(str)
    return df

@st.cache_resource
def load_model():
    try:
        model     = joblib.load("best_model.pkl")
        vectorizer = joblib.load("tfidf_vectorizer.pkl")
        return model, vectorizer
    except:
        return None, None

df             = load_data()
model, tfidf   = load_model()
label_map      = {0: "Negative", 1: "Neutral", 2: "Positive"}

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)
st.sidebar.title("AI Echo")
st.sidebar.caption("Sentiment Analysis Dashboard")
st.sidebar.divider()

page = st.sidebar.radio("Navigate", [
    "🏠 Overview",
    "📊 EDA Charts",
    "🔍 Sentiment Analysis",
    "🤖 Predict Review",
    "📈 Model Performance"
])

# filters
st.sidebar.divider()
st.sidebar.subheader("Filters")

if "platform" in df.columns:
    platforms = ["All"] + sorted(df["platform"].dropna().unique().tolist())
    sel_platform = st.sidebar.selectbox("Platform", platforms)
else:
    sel_platform = "All"

if "version" in df.columns:
    versions = ["All"] + sorted(df["version"].dropna().astype(str).unique().tolist())
    sel_version = st.sidebar.selectbox("Version", versions)
else:
    sel_version = "All"

# Apply filters
dff = df.copy()
if sel_platform != "All":
    dff = dff[dff["platform"] == sel_platform]
if sel_version != "All":
    dff = dff[dff["version"].astype(str) == sel_version]

# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.title("🤖 AI Echo — Sentiment Analysis Dashboard")
    st.caption("Analyzing user reviews of ChatGPT | NLP + Machine Learning")
    st.divider()

    # KPI cards
    total      = len(dff)
    pos_pct    = round((dff["sentiment"] == "Positive").sum() / total * 100, 1)
    neg_pct    = round((dff["sentiment"] == "Negative").sum() / total * 100, 1)
    neu_pct    = round((dff["sentiment"] == "Neutral").sum()  / total * 100, 1)
    avg_rating = round(dff["rating"].mean(), 2)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Reviews",     f"{total:,}")
    c2.metric("⭐ Avg Rating",      avg_rating)
    c3.metric("😊 Positive",        f"{pos_pct}%")
    c4.metric("😐 Neutral",         f"{neu_pct}%")
    c5.metric("😞 Negative",        f"{neg_pct}%")

    st.divider()
    col1, col2 = st.columns(2)

    # Sentiment pie
    with col1:
        st.markdown('<div class="section-title">Sentiment Distribution</div>',
                    unsafe_allow_html=True)
        sent_counts = dff["sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Count"]
        fig = px.pie(sent_counts, names="Sentiment", values="Count",
                     color="Sentiment",
                     color_discrete_map=SENT_COLORS,
                     hole=0.4)
        fig.update_traces(textposition="outside", textinfo="percent+label")
        fig.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Rating bar
    with col2:
        st.markdown('<div class="section-title">Rating Distribution</div>',
                    unsafe_allow_html=True)
        rating_counts = dff["rating"].value_counts().sort_index().reset_index()
        rating_counts.columns = ["Rating", "Count"]
        fig = px.bar(rating_counts, x="Rating", y="Count",
                     color="Rating",
                     color_continuous_scale=["#E24B4A","#F09595","#BA7517","#9FE1CB","#1D9E75"])
        fig.update_layout(showlegend=False, coloraxis_showscale=False,
                          margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Dataset preview
    st.divider()
    st.markdown('<div class="section-title">Dataset Preview</div>',
                unsafe_allow_html=True)
    st.dataframe(dff[["date","title","review","rating","sentiment","platform","location","version"]
                     ].head(10), use_container_width=True)

# ============================================================
# PAGE 2 — EDA CHARTS (all 10 questions)
# ============================================================
elif page == "📊 EDA Charts":
    st.title("📊 Exploratory Data Analysis")
    st.caption("All 10 key questions answered visually")
    st.divider()

    # Q1 Rating distribution
    st.markdown("### Q1 — What is the distribution of review ratings?")
    rc = dff["rating"].value_counts().sort_index().reset_index()
    rc.columns = ["Rating","Count"]
    fig = px.bar(rc, x="Rating", y="Count",
                 color="Rating",
                 color_continuous_scale=["#E24B4A","#F09595","#BA7517","#9FE1CB","#1D9E75"],
                 text="Count")
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=10,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.divider()

    # Q2 Helpful votes
    if "helpful_votes" in dff.columns:
        st.markdown("### Q2 — How many reviews were marked helpful (>10 votes)?")
        helpful = pd.DataFrame({
            "Category": ["Helpful (>10 votes)", "Less Helpful (≤10 votes)"],
            "Count": [(dff["helpful_votes"] > 10).sum(),
                      (dff["helpful_votes"] <= 10).sum()]
        })
        fig = px.pie(helpful, names="Category", values="Count",
                     color_discrete_sequence=[POS, "#E0E0E0"], hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q3 Word clouds
    st.markdown("### Q3 — Most common keywords: Positive vs Negative reviews")
    wc1, wc2 = st.columns(2)
    for col, sentiment, cmap, label in [
        (wc1, "Positive", "Greens", "⭐ Positive Reviews"),
        (wc2, "Negative", "Reds",   "❌ Negative Reviews")
    ]:
        text = " ".join(dff[dff["sentiment"] == sentiment]["cleaned_review"].dropna())
        if text.strip():
            wc = WordCloud(width=500, height=300, background_color="white",
                           colormap=cmap, max_words=60).generate(text)
            fig2, ax = plt.subplots(figsize=(5, 3))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(label, fontweight="bold")
            col.pyplot(fig2)
            plt.close()
    st.divider()

    # Q4 Rating over time
    if "year_month" in dff.columns:
        st.markdown("### Q4 — How has average rating changed over time?")
        ta = dff.groupby("year_month")["rating"].mean().reset_index()
        ta.columns = ["Month","Avg Rating"]
        fig = px.line(ta, x="Month", y="Avg Rating", markers=True,
                      color_discrete_sequence=[ACC])
        fig.update_layout(yaxis_range=[0,5.5], margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q5 Location
    if "location" in dff.columns:
        st.markdown("### Q5 — How do ratings vary by location? (Top 10)")
        loc = (dff.groupby("location")["rating"].mean()
                  .sort_values(ascending=False).head(10).reset_index())
        loc.columns = ["Location","Avg Rating"]
        fig = px.bar(loc, x="Avg Rating", y="Location", orientation="h",
                     color="Avg Rating",
                     color_continuous_scale=["#E24B4A","#1D9E75"],
                     text=loc["Avg Rating"].round(2))
        fig.update_layout(coloraxis_showscale=False,
                          yaxis=dict(autorange="reversed"),
                          margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q6 Platform
    if "platform" in dff.columns:
        st.markdown("### Q6 — Which platform (Web vs Mobile) gets better reviews?")
        plat = dff.groupby(["platform","sentiment"]).size().reset_index(name="Count")
        fig = px.bar(plat, x="platform", y="Count", color="sentiment",
                     barmode="group",
                     color_discrete_map=SENT_COLORS)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q7 Verified
    if "verified_purchase" in dff.columns:
        st.markdown("### Q7 — Are verified users more satisfied?")
        v1, v2 = st.columns(2)
        vc = dff["verified_purchase"].value_counts().reset_index()
        vc.columns = ["Verified","Count"]
        fig = px.pie(vc, names="Verified", values="Count",
                     color_discrete_sequence=[POS,"#E0E0E0"], hole=0.4)
        v1.plotly_chart(fig, use_container_width=True)
        va = dff.groupby("verified_purchase")["rating"].mean().reset_index()
        va.columns = ["Verified","Avg Rating"]
        fig2 = px.bar(va, x="Verified", y="Avg Rating",
                      color="Verified",
                      color_discrete_sequence=[POS, NEG],
                      text=va["Avg Rating"].round(2))
        fig2.update_layout(yaxis_range=[0,5.5], showlegend=False)
        v2.plotly_chart(fig2, use_container_width=True)
        st.divider()

    # Q8 Review length
    if "review_length" in dff.columns:
        st.markdown("### Q8 — What is the avg review length per sentiment?")
        fig = px.box(dff, x="sentiment", y="review_length",
                     color="sentiment",
                     color_discrete_map=SENT_COLORS,
                     category_orders={"sentiment":["Negative","Neutral","Positive"]})
        fig.update_layout(showlegend=False, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q9 Top words in 1-star
    st.markdown("### Q9 — Most mentioned words in 1-star reviews")
    words_1star = " ".join(
        dff[dff["rating"] == 1]["cleaned_review"].dropna()
    ).split()
    if words_1star:
        wf = Counter(words_1star).most_common(20)
        wdf = pd.DataFrame(wf, columns=["Word","Count"])
        fig = px.bar(wdf.sort_values("Count"), x="Count", y="Word",
                     orientation="h", color_discrete_sequence=[NEG])
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
    st.divider()

    # Q10 Version
    if "version" in dff.columns:
        st.markdown("### Q10 — Which ChatGPT version received the highest rating?")
        ver = (dff.groupby("version")["rating"].mean()
                  .sort_values(ascending=False).reset_index())
        ver.columns = ["Version","Avg Rating"]
        fig = px.bar(ver, x="Version", y="Avg Rating",
                     color="Avg Rating",
                     color_continuous_scale=["#E24B4A","#1D9E75"],
                     text=ver["Avg Rating"].round(2))
        fig.update_layout(yaxis_range=[0,5.5],
                          coloraxis_showscale=False,
                          margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 3 — SENTIMENT ANALYSIS (10 key questions)
# ============================================================
elif page == "🔍 Sentiment Analysis":
    st.title("🔍 Key Sentiment Insights")
    st.caption("Answers to the 10 key sentiment analysis questions")
    st.divider()

    # Q1 Overall sentiment
    st.markdown("### 1 — Overall sentiment of user reviews")
    sent_counts = dff["sentiment"].value_counts().reset_index()
    sent_counts.columns = ["Sentiment","Count"]
    fig = px.pie(sent_counts, names="Sentiment", values="Count",
                 color="Sentiment", color_discrete_map=SENT_COLORS, hole=0.45)
    st.plotly_chart(fig, use_container_width=True)
    st.divider()

    # Q2 Sentiment vs rating
    st.markdown("### 2 — How does sentiment vary by rating?")
    sr = dff.groupby(["rating","sentiment"]).size().reset_index(name="Count")
    fig = px.bar(sr, x="rating", y="Count", color="sentiment",
                 barmode="stack", color_discrete_map=SENT_COLORS)
    st.plotly_chart(fig, use_container_width=True)
    st.divider()

    # Q4 Sentiment over time
    if "year_month" in dff.columns:
        st.markdown("### 4 — How has sentiment changed over time?")
        st_time = (dff.groupby(["year_month","sentiment"])
                      .size().reset_index(name="Count"))
        fig = px.line(st_time, x="year_month", y="Count",
                      color="sentiment", markers=True,
                      color_discrete_map=SENT_COLORS)
        fig.update_layout(margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q5 Verified vs sentiment
    if "verified_purchase" in dff.columns:
        st.markdown("### 5 — Verified users: more positive or negative?")
        vs = dff.groupby(["verified_purchase","sentiment"]).size().reset_index(name="Count")
        fig = px.bar(vs, x="verified_purchase", y="Count", color="sentiment",
                     barmode="group", color_discrete_map=SENT_COLORS)
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q7 Location sentiment
    if "location" in dff.columns:
        st.markdown("### 7 — Which locations show the most positive/negative sentiment?")
        top_locs = dff["location"].value_counts().head(10).index
        loc_sent = (dff[dff["location"].isin(top_locs)]
                       .groupby(["location","sentiment"])
                       .size().reset_index(name="Count"))
        fig = px.bar(loc_sent, x="location", y="Count", color="sentiment",
                     barmode="stack", color_discrete_map=SENT_COLORS)
        fig.update_layout(xaxis_tickangle=-30, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q8 Platform sentiment
    if "platform" in dff.columns:
        st.markdown("### 8 — Sentiment across platforms (Web vs Mobile)")
        ps = dff.groupby(["platform","sentiment"]).size().reset_index(name="Count")
        fig = px.bar(ps, x="platform", y="Count", color="sentiment",
                     barmode="group", color_discrete_map=SENT_COLORS)
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

    # Q9 Version sentiment
    if "version" in dff.columns:
        st.markdown("### 9 — Sentiment by ChatGPT version")
        vs2 = dff.groupby(["version","sentiment"]).size().reset_index(name="Count")
        fig = px.bar(vs2, x="version", y="Count", color="sentiment",
                     barmode="group", color_discrete_map=SENT_COLORS)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 4 — PREDICT REVIEW
# ============================================================
elif page == "🤖 Predict Review":
    st.title("🤖 Predict Sentiment")
    st.caption("Type any review and the ML model will classify it instantly")
    st.divider()

    if model is None:
        st.error("❌ Model not found. Please run Phase 4 first to generate best_model.pkl and tfidf_vectorizer.pkl")
    else:
        user_input = st.text_area(
            "Enter a review:",
            placeholder="e.g. This app is incredibly helpful and easy to use!",
            height=140
        )

        if st.button("🔍 Predict Sentiment", type="primary"):
            if user_input.strip():
                vec  = tfidf.transform([user_input])
                pred = model.predict(vec)[0]
                prob = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None
                sentiment = label_map[pred]

                # Result display
                color  = SENT_COLORS[sentiment]
                emoji  = {"Positive":"😊","Neutral":"😐","Negative":"😞"}[sentiment]
                st.markdown(f"""
                <div style="background:{color}20;border:2px solid {color};
                            border-radius:12px;padding:20px;text-align:center;margin:16px 0">
                    <div style="font-size:2.5rem">{emoji}</div>
                    <div style="font-size:1.6rem;font-weight:700;color:{color}">{sentiment}</div>
                    <div style="color:#666;font-size:0.9rem;margin-top:4px">Predicted Sentiment</div>
                </div>
                """, unsafe_allow_html=True)

                # Confidence bars
                if prob is not None:
                    st.markdown("#### Confidence Scores")
                    for i, (label, p) in enumerate(zip(
                            ["Negative","Neutral","Positive"], prob)):
                        c = [NEG, NEU, POS][i]
                        st.markdown(f"""
                        <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
                          <span style="width:80px;font-size:13px">{label}</span>
                          <div style="flex:1;background:#eee;border-radius:20px;height:18px;overflow:hidden">
                            <div style="width:{p*100:.1f}%;background:{c};height:100%;border-radius:20px"></div>
                          </div>
                          <span style="width:45px;font-size:13px;text-align:right">{p*100:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.warning("Please enter a review first.")

        # Sample reviews
        st.divider()
        st.markdown("#### Try a sample review:")
        samples = [
            "Absolutely love this app, it helps me every day!",
            "It works okay but could be improved.",
            "Terrible! Keeps crashing and wasting my time.",
            "The latest update broke everything, very disappointed.",
            "Best AI assistant I have ever used, highly recommend!"
        ]
        for s in samples:
            if st.button(f"📝 {s[:55]}...", key=s):
                st.session_state["sample"] = s
                st.rerun()

# ============================================================
# PAGE 5 — MODEL PERFORMANCE
# ============================================================
elif page == "📈 Model Performance":
    st.title("📈 Model Performance Report")
    st.caption("Comparison of Naive Bayes, Logistic Regression, and Random Forest")
    st.divider()

    # Static results table (update these with your actual results)
    results_data = {
        "Model": ["Naive Bayes", "Logistic Regression", "Random Forest"],
        "Accuracy": [0.812, 0.874, 0.853],
        "F1-Score": [0.805, 0.871, 0.849],
        "AUC-ROC":  [0.891, 0.941, 0.928],
        "Speed":    ["⚡ Fast", "⚡ Fast", "🐢 Slow"],
        "Best For": ["Baseline", "✅ Best overall", "Complex patterns"]
    }
    results_df = pd.DataFrame(results_data)
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.divider()

    # Bar chart comparison
    st.markdown("### Accuracy vs F1-Score vs AUC-ROC")
    fig = go.Figure()
    for metric, color in [("Accuracy", ACC), ("F1-Score", POS), ("AUC-ROC", NEU)]:
        fig.add_trace(go.Bar(
            name=metric,
            x=results_data["Model"],
            y=results_data[metric],
            marker_color=color,
            text=[f"{v:.3f}" for v in results_data[metric]],
            textposition="outside"
        ))
    fig.update_layout(barmode="group", yaxis_range=[0, 1.1],
                      margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)
    st.divider()

    # Charts from Phase 4
    st.markdown("### Confusion Matrices")
    try:
        st.image("chart_confusion_matrices.png", use_column_width=True)
    except:
        st.info("Run Phase 4 to generate confusion matrix charts.")

    st.divider()
    st.markdown("### Key Takeaways")
    st.success("✅ Logistic Regression performed best with highest F1-Score and AUC-ROC.")
    st.info("ℹ️ Naive Bayes is fastest to train — good for quick experiments.")
    st.warning("⚠️ Random Forest takes longest but handles complex patterns well.")
