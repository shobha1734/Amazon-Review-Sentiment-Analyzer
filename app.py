
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from transformers import pipeline
from langdetect import detect, LangDetectException

# ══════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Amazon Review Analyzer",
    page_icon="🛍️",
    layout="wide"
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .positive-review {
        background: #d4edda;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #28a745;
        margin: 10px 0;
        font-size: 0.9em;
    }
    .negative-review {
        background: #f8d7da;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #dc3545;
        margin: 10px 0;
        font-size: 0.9em;
    }
    div[data-testid="metric-container"] {
        background: white;
        border-radius: 8px;
        padding: 10px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════
RAPIDAPI_KEY  = "d16dadbb17msh227dc357e0d20ddp1e6ea8jsn40c94c1296a6"   # ← paste your RapidAPI key
RAPIDAPI_HOST = "real-time-amazon-data.p.rapidapi.com"
HEADERS       = {
    "X-RapidAPI-Key":  RAPIDAPI_KEY,
    "X-RapidAPI-Host": RAPIDAPI_HOST
}
MAX_PRODUCTS  = 5

# Star filters — fetch 8 reviews per star separately
STAR_FILTERS = [
    "five_star",
    "four_star",
    "three_star",
    "two_star",
    "one_star"
]

# ══════════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=128
    )

# ══════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════
def is_english(text):
    try:
        return detect(text) == "en"
    except LangDetectException:
        return False

def search_products(query):
    try:
        r = requests.get(
            f"https://{RAPIDAPI_HOST}/search",
            headers=HEADERS,
            params={
                "query":   query,
                "page":    "1",
                "country": "US"
            },
            timeout=10
        )
        return r.json().get("data", {}).get("products", [])
    except Exception as e:
        st.error(f"❌ Search failed: {e}")
        return []

def get_all_reviews(asin):
    """
    Fetch reviews by each star rating separately
    5 star filters × 8 reviews = up to 40 unique reviews
    """
    all_reviews = []
    seen_texts  = set()
    dist        = {}
    total       = 0

    progress = st.progress(0, text="Starting to fetch reviews...")

    for i, star in enumerate(STAR_FILTERS):
        try:
            r = requests.get(
                f"https://{RAPIDAPI_HOST}/product-reviews",
                headers=HEADERS,
                params={
                    "asin":                    asin,
                    "page":                    "1",
                    "country":                 "US",
                    "sort_by":                 "TOP_REVIEWS",
                    "verified_purchases_only": "false",
                    "filter_by_star":          star
                },
                timeout=10
            )
            data         = r.json()
            page_reviews = data.get("data", {}).get("reviews", [])

            # Grab distribution and total from first call
            if i == 0:
                dist  = data.get("data", {}).get("rating_distribution", {})
                total = data.get("data", {}).get("total_ratings", 0)

            # Add only unique reviews
            new_count = 0
            for review in page_reviews:
                text = review.get("review_comment", "")
                if text and text not in seen_texts:
                    seen_texts.add(text)
                    all_reviews.append(review)
                    new_count += 1

            progress.progress(
                (i + 1) / len(STAR_FILTERS),
                text=f"Fetching {star.replace('_', ' ')} reviews... "
                     f"({len(all_reviews)} unique reviews so far)"
            )

        except Exception as e:
            st.warning(f"⚠️ Could not fetch {star} reviews: {e}")
            continue

    progress.empty()
    return all_reviews, dist, total

def analyze_reviews(reviews):
    """
    Filter English reviews and run DistilBERT
    """
    model            = load_model()
    positive_reviews = []
    negative_reviews = []
    skipped          = 0

    progress = st.progress(0, text="Analyzing reviews...")

    for i, r in enumerate(reviews):
        text    = r.get("review_comment", "")
        title_r = r.get("review_title",   "")
        stars   = r.get("review_star_rating", "N/A")

        # Skip empty
        if not text or len(text.strip()) < 10:
            skipped += 1
            continue

        # Skip non-English
        if not is_english(text):
            skipped += 1
            continue

        # Run DistilBERT
        pred       = model(text[:512])[0]
        label      = pred["label"]
        confidence = round(pred["score"] * 100, 1)

        entry = {
            "title":      title_r,
            "text":       text,
            "stars":      stars,
            "label":      label,
            "confidence": confidence
        }

        if label == "POSITIVE":
            positive_reviews.append(entry)
        else:
            negative_reviews.append(entry)

        progress.progress(
            (i + 1) / len(reviews),
            text=f"Analyzing review {i+1} of {len(reviews)}..."
        )

    progress.empty()
    return positive_reviews, negative_reviews, skipped

def get_verdict(score):
    if score >= 4.0:
        return "✅ Highly Recommended!", "success"
    elif score >= 3.0:
        return "⚠️ Mixed Reviews — Read carefully before buying", "warning"
    else:
        return "❌ Not Recommended — Most customers are unhappy", "error"

# ══════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════
defaults = {
    "page":     "search",
    "products": [],
    "selected": None,
    "query":    ""
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════
st.markdown("# 🛍️ Amazon Review Analyzer")
st.markdown("#### Powered by DistilBERT — Real reviews, Real AI insights")
st.markdown("---")

# ══════════════════════════════════════════════════════
# PAGE 1 — SEARCH
# ══════════════════════════════════════════════════════
if st.session_state["page"] == "search":

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "",
            value=st.session_state["query"],
            placeholder="🔍 Search any Amazon product... e.g. Sony headphones, Nike shoes",
            key="search_input"
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button("Search 🔍", use_container_width=True)

    if search_btn and query:
        st.session_state["query"]    = query
        st.session_state["products"] = []
        with st.spinner("🔍 Searching Amazon..."):
            st.session_state["products"] = search_products(query)
        if not st.session_state["products"]:
            st.error("❌ No products found. Try a different search term.")

    if st.session_state["products"]:
        st.markdown(f"### 📦 Results for '{st.session_state['query']}'")
        st.markdown("Click **Analyze** on any product")
        st.markdown("---")

        for i, p in enumerate(st.session_state["products"][:MAX_PRODUCTS]):
            c1, c2, c3 = st.columns([1, 5, 1])

            with c1:
                if p.get("product_photo"):
                    st.image(p["product_photo"], width=90)
                else:
                    st.markdown("🖼️")

            with c2:
                st.markdown(f"**{p['product_title'][:120]}**")
                ca, cb, cc = st.columns(3)
                ca.markdown(f"⭐ **{p.get('product_star_rating', 'N/A')}** / 5")
                cb.markdown(f"💬 **{p.get('product_num_ratings', 'N/A')}** ratings")
                cc.markdown(f"💰 **{p.get('product_price', 'N/A')}**")

            with c3:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Analyze 🔍", key=f"btn_{i}", use_container_width=True):
                    st.session_state["selected"] = {
                        "asin":          p["asin"],
                        "title":         p["product_title"],
                        "photo":         p.get("product_photo", ""),
                        "amazon_rating": p.get("product_star_rating", "N/A"),
                        "price":         p.get("product_price", "N/A"),
                        "num_ratings":   p.get("product_num_ratings", "N/A")
                    }
                    st.session_state["page"] = "results"
                    st.rerun()

            st.markdown("---")

# ══════════════════════════════════════════════════════
# PAGE 2 — RESULTS
# ══════════════════════════════════════════════════════
elif st.session_state["page"] == "results":

    product       = st.session_state["selected"]
    asin          = product["asin"]
    title         = product["title"]
    photo         = product["photo"]
    amazon_rating = product["amazon_rating"]
    price         = product["price"]
    num_ratings   = product["num_ratings"]

    # Back button
    if st.button("← Back to Search"):
        st.session_state["page"] = "search"
        st.rerun()

    # Product header
    st.markdown(f"## 🔎 {title[:100]}")
    c1, c2 = st.columns([1, 5])
    with c1:
        if photo:
            st.image(photo, width=160)
    with c2:
        st.markdown(f"**⭐ Amazon Rating:** {amazon_rating} / 5")
        st.markdown(f"**💬 Total Ratings:** {num_ratings}")
        st.markdown(f"**💰 Price:** {price}")
        st.markdown(f"**🔑 ASIN:** `{asin}`")

    st.markdown("---")

    # ── Fetch Reviews ──────────────────────────────────
    st.markdown("### 📥 Step 1 — Fetching Reviews by Star Rating")
    st.caption("Fetching 5-star, 4-star, 3-star, 2-star and 1-star reviews separately for diversity")
    reviews, dist, total_ratings = get_all_reviews(asin)

    if not reviews:
        st.error("❌ No reviews found. Go back and try another product.")
        st.stop()

    st.success(f"✅ Fetched **{len(reviews)} unique reviews** across all star ratings")

    # ── Analyze Reviews ────────────────────────────────
    st.markdown("### 🤖 Step 2 — Running DistilBERT Sentiment Analysis")
    st.caption("English reviews only — non-English reviews are skipped")
    positive_reviews, negative_reviews, skipped = analyze_reviews(reviews)

    total           = len(positive_reviews) + len(negative_reviews)
    pos_pct         = len(positive_reviews) / total * 100 if total else 0
    neg_pct         = len(negative_reviews) / total * 100 if total else 0
    sentiment_score = round((pos_pct / 100) * 5, 1)

    if total == 0:
        st.error("❌ No English reviews found. Go back and try another product.")
        st.stop()

    st.success(
        f"✅ Analyzed **{total} English reviews** | "
        f"Skipped **{skipped}** (non-English or empty)"
    )

    st.markdown("---")

    # ── Metrics ────────────────────────────────────────
    st.markdown("## 📊 Analysis Results")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("⭐ Amazon Rating",      f"{amazon_rating}/5")
    m2.metric("🤖 AI Sentiment Score", f"{sentiment_score}/5")
    m3.metric("✅ Positive",           f"{len(positive_reviews)} ({pos_pct:.1f}%)")
    m4.metric("❌ Negative",           f"{len(negative_reviews)} ({neg_pct:.1f}%)")
    m5.metric("📝 Total Analyzed",     str(total))
    m6.metric("🌍 Skipped",            str(skipped))

    st.markdown("---")

    # ── Charts Row ─────────────────────────────────────
    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown("### 🥧 Sentiment Breakdown")
        fig1 = go.Figure(go.Pie(
            labels=["Positive", "Negative"],
            values=[len(positive_reviews), len(negative_reviews)],
            hole=0.6,
            marker_colors=["#2ecc71", "#e74c3c"],
            textinfo="label+percent",
            hoverinfo="label+value"
        ))
        fig1.update_layout(
            height=350,
            showlegend=True,
            annotations=[{
                "text":      f"<b>{sentiment_score}/5</b>",
                "x":         0.5,
                "y":         0.5,
                "font_size": 22,
                "showarrow": False
            }]
        )
        st.plotly_chart(fig1, use_container_width=True)

    with ch2:
        st.markdown("### ⭐ Amazon Rating Distribution")
        stars_df = pd.DataFrame({
            "Stars": ["5 ⭐", "4 ⭐", "3 ⭐", "2 ⭐", "1 ⭐"],
            "Pct":   [
                dist.get("5", 0),
                dist.get("4", 0),
                dist.get("3", 0),
                dist.get("2", 0),
                dist.get("1", 0)
            ]
        })
        fig2 = px.bar(
            stars_df,
            x="Pct", y="Stars",
            orientation="h",
            color="Pct",
            color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
            text="Pct"
        )
        fig2.update_traces(texttemplate="%{text}%", textposition="outside")
        fig2.update_layout(
            height=350,
            coloraxis_showscale=False,
            xaxis_title="Percentage of Reviews",
            yaxis_title=""
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Confidence Chart ───────────────────────────────
    st.markdown("### 📈 DistilBERT Confidence Per Review")
    all_results = positive_reviews + negative_reviews
    df_conf     = pd.DataFrame([{
        "Review":     f"#{i+1} ({r['stars']}⭐)",
        "Confidence": r["confidence"],
        "Sentiment":  r["label"]
    } for i, r in enumerate(all_results)])

    fig3 = px.bar(
        df_conf,
        x="Review",
        y="Confidence",
        color="Sentiment",
        color_discrete_map={
            "POSITIVE": "#2ecc71",
            "NEGATIVE": "#e74c3c"
        },
        title="How confident was the AI about each review?"
    )
    fig3.update_layout(
        height=400,
        xaxis_tickangle=-45,
        yaxis_title="Confidence (%)",
        yaxis_range=[0, 100]
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── Amazon vs AI ───────────────────────────────────
    st.markdown("### 🆚 Amazon Rating vs AI Sentiment Score")
    try:
        amazon_num = float(str(amazon_rating).split()[0])
    except:
        amazon_num = 0

    fig4 = px.bar(
        pd.DataFrame({
            "Source": ["Amazon Rating", "AI Sentiment Score"],
            "Score":  [amazon_num, sentiment_score],
            "Color":  ["Amazon Rating", "AI Sentiment Score"]
        }),
        x="Source",
        y="Score",
        color="Color",
        color_discrete_map={
            "Amazon Rating":      "#FF9900",
            "AI Sentiment Score": "#3498db"
        },
        text="Score",
        range_y=[0, 5]
    )
    fig4.update_traces(texttemplate="%{text}/5", textposition="outside")
    fig4.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)
    st.caption(
        "**Amazon Rating** = average of all star ratings | "
        "**AI Score** = DistilBERT sentiment on English reviews"
    )

    st.markdown("---")

    # ── Sample Reviews ─────────────────────────────────
    st.markdown("## 💬 Sample Reviews")
    r1, r2 = st.columns(2)

    with r1:
        st.markdown("### 😊 Top Positive Reviews")
        if positive_reviews:
            top_pos = sorted(
                positive_reviews,
                key=lambda x: x["confidence"],
                reverse=True
            )[:5]
            for r in top_pos:
                st.markdown(f"""
                <div class="positive-review">
                    <strong>⭐ {r['stars']} stars — {r['title']}</strong>
                    <br><br>
                    {r['text'][:300]}...
                    <br><br>
                    <small>🤖 AI Confidence: <b>{r['confidence']}%</b></small>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No positive reviews found.")

    with r2:
        st.markdown("### 😞 Top Negative Reviews")
        if negative_reviews:
            top_neg = sorted(
                negative_reviews,
                key=lambda x: x["confidence"],
                reverse=True
            )[:5]
            for r in top_neg:
                st.markdown(f"""
                <div class="negative-review">
                    <strong>⭐ {r['stars']} stars — {r['title']}</strong>
                    <br><br>
                    {r['text'][:300]}...
                    <br><br>
                    <small>🤖 AI Confidence: <b>{r['confidence']}%</b></small>
                </div>""", unsafe_allow_html=True)
        else:
            st.info("No negative reviews found.")

    st.markdown("---")

    # ── Final Verdict ──────────────────────────────────
    st.markdown("## 🏆 Final Verdict")
    verdict_text, verdict_type = get_verdict(sentiment_score)

    if verdict_type == "success":
        st.success(f"{verdict_text} &nbsp; AI Score: **{sentiment_score}/5**")
    elif verdict_type == "warning":
        st.warning(f"{verdict_text} &nbsp; AI Score: **{sentiment_score}/5**")
    else:
        st.error(f"{verdict_text} &nbsp; AI Score: **{sentiment_score}/5**")

    # Summary table
    st.markdown("### 📋 Summary")
    st.table(pd.DataFrame({
        "Metric": [
            "Amazon Rating",
            "AI Sentiment Score",
            "Positive Reviews",
            "Negative Reviews",
            "Total Analyzed",
            "Non-English Skipped"
        ],
        "Value": [
            f"{amazon_rating}/5",
            f"{sentiment_score}/5",
            f"{len(positive_reviews)} ({pos_pct:.1f}%)",
            f"{len(negative_reviews)} ({neg_pct:.1f}%)",
            str(total),
            str(skipped)
        ]
    }))

    st.markdown("---")
    st.caption(
        "Built with DistilBERT (Hugging Face) + RapidAPI | "
        "English reviews only | "
        "Fetches reviews across all star ratings for balanced analysis"
    )