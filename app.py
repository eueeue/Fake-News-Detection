import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# ---------------- Load Model ----------------
with open("fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# ---------------- Load Dataset ----------------
fake_df = pd.read_csv("data/Fake.csv")
true_df = pd.read_csv("data/True.csv")

# ---------------- Sidebar ----------------
st.sidebar.title("📚 About Project")

st.sidebar.write("""
This project detects whether a news article is **Fake** or **Real** using Machine Learning.

### 🤖 Model Used
- Logistic Regression

### 📝 Feature Extraction
- TF-IDF Vectorizer

### 🎯 Accuracy
- **98.31%**

### 👩‍💻 Developed By
Nehal Goyal
""")

# ---------------- Main Title ----------------
st.title("📰 AI Fake News Detection")

st.markdown("""
Detect whether a news article is **Fake** or **Real** using Artificial Intelligence.
""")

st.divider()

# ---------------- Project Statistics ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🎯 Accuracy", "98.31%")

with col2:
    st.metric("📰 Dataset", "44,898")

with col3:
    st.metric("🤖 Model", "Logistic Regression")

st.divider()

# ---------------- Dataset Distribution ----------------
st.subheader("📊 Dataset Distribution")

fake_count = len(fake_df)
real_count = len(true_df)

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    ["Fake News", "Real News"],
    [fake_count, real_count]
)

ax.set_title("Fake vs Real News Articles")
ax.set_ylabel("Number of Articles")

# Display values on top of bars
for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height)}",
        ha="center",
        va="bottom"
    )

st.pyplot(fig)

st.divider()

# ---------------- Text Input ----------------
news = st.text_area(
    "✍️ Paste News Article Here",
    height=220,
    placeholder="Paste the complete news article..."
)

# ---------------- Analyze Button ----------------
if st.button("🔍 Analyze News", use_container_width=True):

    if news.strip() == "":
        st.warning("⚠️ Please enter a news article.")

    else:

        # Convert text into TF-IDF features
        news_vector = vectorizer.transform([news])

        # Predict Fake or Real
        prediction = model.predict(news_vector)

        # Get prediction confidence
        probabilities = model.predict_proba(news_vector)
        confidence = max(probabilities[0]) * 100

        st.divider()

        if prediction[0] == 0:
            st.error("🚨 Fake News Detected")
            st.metric("🎯 Confidence", f"{confidence:.2f}%")

        else:
            st.success("✅ Real News Detected")
            st.metric("🎯 Confidence", f"{confidence:.2f}%")