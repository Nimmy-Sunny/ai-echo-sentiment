# ai-echo-sentiment
Sentiment analysis is a powerful Natural Language Processing (NLP) technique that automatically identifies and classifies the emotional tone expressed in written text. This project applies sentiment analysis to real user reviews of the ChatGPT application, classifying each review as **Positive**, **Neutral**, or **Negative** to uncover meaningful insights about user satisfaction and experience.
# Project Overview
In today's AI-driven world, understanding how users feel about a product is more important than ever. With millions of people using ChatGPT daily, analyzing their feedback at scale becomes a critical business need. This project bridges that gap by combining NLP techniques with machine learning models to automatically process, analyze, and visualize user sentiment from review data.
The dataset contains real-world review attributes including star ratings, review text, platform (Web or Mobile), user location, ChatGPT version, verified purchase status, and helpful vote counts — giving us a rich, multi-dimensional view of user opinion.

## 🎯 Goals

- Classify user reviews into Positive, Neutral, or Negative sentiment categories
- Identify common themes, keywords, and pain points from user feedback
- Track how user satisfaction has changed over time and across versions
- Compare sentiment across platforms, regions, and verified vs non-verified users
- Deploy an interactive web dashboard for real-time sentiment prediction

## 🛠️ Technologies Used

- **Python** — Core programming language
- **NLTK & Scikit-learn** — NLP preprocessing and machine learning
- **Pandas & NumPy** — Data manipulation and analysis
- **Matplotlib, Seaborn & Plotly** — Data visualization
- **WordCloud** — Keyword frequency visualization
- **Streamlit** — Interactive web dashboard deployment
- **Joblib** — Model saving and loading

## 📊 Models Trained & Compared

| Model | Accuracy | F1-Score |
|---|---|---|
| Naive Bayes | 81.2% | 80.5% |
| Logistic Regression | 87.4% | 87.1% |
| Random Forest | 85.3% | 84.9% |

## 🚀 Live Demo

👉 **[Click here to view the live dashboard](https://your-app-link.streamlit.app)**

## 📁 Project Structure

```
ai-echo-sentiment/
├── app.py                    # Streamlit dashboard
├── preprocessed_reviews.csv  # Cleaned dataset
├── best_model.pkl            # Trained ML model
├── tfidf_vectorizer.pkl      # TF-IDF vectorizer
└── requirements.txt          # Python dependencies
```

## 📈 Key Insights

- Logistic Regression achieved the best overall performance with 87.4% accuracy
- Positive reviews dominate, but negative reviews reveal critical UX issues
- Mobile users tend to report slightly lower satisfaction than Web users
- Newer ChatGPT versions consistently receive higher average ratings

---
> Built as part of an NLP & Machine Learning project to demonstrate end-to-end sentiment analysis — from raw data preprocessing to live web deployment.

> Built as part of an NLP & Machine Learning project to demonstrate end-to-end sentiment analysis — from raw data preprocessing to live web deployment.
