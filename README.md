# Amazon-Review-Sentiment-Analyzer
An AI-powered web app that analyzes real Amazon product reviews using DistilBERT

## 🎯 What Does This App Do?

Ever spent 30 minutes reading Amazon reviews before buying something?

This app does it for you in seconds.

- 🔍 **Search** any Amazon product by name
- 📥 **Fetch** real customer reviews automatically
- 🤖 **Analyze** every review using DistilBERT AI
- 📊 **Show** sentiment breakdown with beautiful charts
- 🏆 **Give** a final Buy or Skip verdict

## 🖥️ Live Demo

🔗 **Try it here →** [amazon-review-analyzer on Hugging Face](https://huggingface.co/spaces/your-username/amazon-review-analyzer)

---

## 🧠 How It Works

User types "Sony headphones"
↓
SerpAPI fetches real Amazon reviews
↓
langdetect filters non-English reviews
↓
DistilBERT reads every review
and classifies it as POSITIVE or NEGATIVE
↓
App calculates AI Sentiment Score (out of 5)
↓
Displays charts + Final Verdict instantly


## 📊 Model Comparison

| Model | Accuracy | F1 Score | Notes |
|---|---|---|---|
| TF-IDF + Logistic Regression | 87.42% | 0.87 | Baseline — counts words only |
| DistilBERT (fine-tuned) | 93%+ | 0.93 | Final model — understands context |

**Why DistilBERT beats TF-IDF:**

| Review |                                   TF-IDF |                                         DistilBERT |
|---|---|---|
| "Not bad at all!" |                     ❌ Negative (sees "bad")                           | ✅ Positive |
| "I wanted to love this..." |            ❌ Positive (sees "love")                          | ✅ Negative |
| "Ok I guess..." |                        ❌ Positive                                       | ✅ Negative |



###  DistilBERT Fine-tuning
**What is DistilBERT?**
A smaller, faster version of BERT (created by Google). Trained on all of Wikipedia. Understands full sentence context — not just individual words.

### 🌍 Step 6 — Language Filtering
DistilBERT only understands English. Non-English reviews would be misclassified.

**Solution:** Used `langdetect` to automatically detect and skip non-English reviews.


### 🖥️ Step 6 — Web Application
Built a full Streamlit web app with:
- 🔍 Product search (SerpAPI)
- 📥 Real review fetching
- 🌍 Language detection (English only)
- 📊 Interactive Plotly charts
- 🏆 Final buy/skip verdict
- ↩️ Session state navigation

---

###  Deployment
Deployed on **Hugging Face Spaces** — free, fast, shareable link
