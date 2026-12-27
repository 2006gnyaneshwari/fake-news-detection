import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Page state
if "page" not in st.session_state:
    st.session_state.page = "home"
if "news_text" not in st.session_state:
    st.session_state.news_text = ""
if "result" not in st.session_state:
    st.session_state.result = None

@st.cache_resource
def load_model():
    return pipeline("text-classification",
                    model="mrm8488/bert-tiny-finetuned-fake-news",
                    top_k=None)

# ---------------- HOME PAGE ----------------
def home_page():
    st.title("📰 Fake News Detector")
    st.subheader("Check any current-affairs news")
    st.write("Paste the full news article below and click Check News.")
    st.caption("Model: Pre-trained BERT | Frontend: Streamlit")

    text = st.text_area("Paste News Here", height=220,
                        placeholder="Paste full news article here...")

    if st.button("🔍 Check News", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Please paste news first")
        else:
            with st.spinner("Checking news..."):
                classifier = load_model()
                output = classifier(text[:512])[0]
                scores = {r["label"]: r["score"] for r in output}
                real = scores.get("LABEL_1", 0)
                fake = scores.get("LABEL_0", 0)

            st.session_state.news_text = text
            st.session_state.result = {"real": real, "fake": fake}
            st.session_state.page = "result"
            st.rerun()

    st.info("Tip: Paste 3-4 lines minimum. One headline alone may give wrong result.")

# ---------------- RESULT PAGE ----------------
def result_page():
    st.title("📊 Result")

    if st.session_state.result is None:
        st.warning("No news checked yet")
        if st.button("⬅️ Go to Home"):
            st.session_state.page = "home"
            st.rerun()
        return

    real = st.session_state.result["real"]
    fake = st.session_state.result["fake"]

    if real > fake:
        st.success(f"✅ REAL NEWS — {real*100:.1f}%")
        st.progress(real)
    else:
        st.error(f"❌ FAKE NEWS — {fake*100:.1f}%")
        st.progress(fake)

    c1, c2 = st.columns(2)
    c1.metric("Real Probability", f"{real*100:.1f}%")
    c2.metric("Fake Probability", f"{fake*100:.1f}%")

    st.subheader("News You Checked")
    st.write(st.session_state.news_text)

    st.divider()
    if st.button("⬅️ Check Another News", type="primary", use_container_width=True):
        st.session_state.page = "home"
        st.session_state.result = None
        st.session_state.news_text = ""
        st.rerun()

# ---------------- NAVIGATION ----------------
if st.session_state.page == "home":
    home_page()
else:
    result_page()
