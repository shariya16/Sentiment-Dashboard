import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from analyzer import analyze_text, analyze_batch, get_sentiment_color

# Page config
st.set_page_config(
    page_title="AI Sentiment Analysis Dashboard",
    page_icon="🎭",
    layout="wide"
)

# Header
st.title("🎭 AI Sentiment Analysis Dashboard")
st.markdown("Analyze text sentiment using NLP models")

# Sidebar
st.sidebar.header("⚙️ Settings")
analysis_mode = st.sidebar.radio(
    "Analysis Mode",
    ["Single Text", "Batch Analysis", "File Upload"]
)

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SINGLE TEXT ----------------
if analysis_mode == "Single Text":
    st.header("📝 Single Text Analysis")

    text_input = st.text_area("Enter text:", height=150)

    if st.button("🔍 Analyze", type="primary") and text_input.strip():
        with st.spinner("Analyzing..."):
            result = analyze_text(text_input)
            st.session_state.history.append(result)

        col1, col2, col3 = st.columns(3)

        col1.metric("Sentiment", result["label"])
        col2.metric("Confidence", f"{result['score']*100:.1f}%")

        # Gauge
        value = result["score"] * 100 if result["label"] == "POSITIVE" else (1 - result["score"]) * 100

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": "Positivity Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": get_sentiment_color(result["label"])}
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

# ---------------- BATCH ----------------
elif analysis_mode == "Batch Analysis":
    st.header("📊 Batch Analysis")

    batch_input = st.text_area("Enter texts (one per line):", height=200)

    if st.button("🔍 Analyze All", type="primary"):
        texts = [t.strip() for t in batch_input.split("\n") if t.strip()]

        if texts:
            with st.spinner("Analyzing..."):
                df = analyze_batch(texts)

            col1, col2, col3 = st.columns(3)

            col1.metric("Total", len(df))
            col2.metric("Positive", (df["label"] == "POSITIVE").sum())
            col3.metric("Negative", (df["label"] == "NEGATIVE").sum())

            fig = px.pie(df, names="label")
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(df, use_container_width=True)

# ---------------- FILE UPLOAD ----------------
else:
    st.header("📁 File Upload")

    file = st.file_uploader("Upload CSV with 'text' column", type=["csv"])

    if file:
        df = pd.read_csv(file)

        if "text" not in df.columns:
            st.error("CSV must contain 'text' column")
        else:
            if st.button("🔍 Analyze File", type="primary"):
                with st.spinner("Processing..."):
                    results_df = analyze_batch(df["text"].astype(str).tolist())

                st.success("Done!")

                fig = px.pie(results_df, names="label")
                st.plotly_chart(fig, use_container_width=True)

                # Wordcloud
                text_data = " ".join(results_df["text"])
                wc = WordCloud(width=400, height=300).generate(text_data)

                fig, ax = plt.subplots()
                ax.imshow(wc)
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

# ---------------- HISTORY ----------------
if st.session_state.history:
    st.sidebar.markdown("---")
    st.sidebar.header("📜 History")

    for item in st.session_state.history[-5:]:
        st.sidebar.write(f"{item['label']} ({item['score']:.2f})")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit & Transformers")