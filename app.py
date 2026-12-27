import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Fake News Detector", page_icon="📰")

if "page" not in st.session_state:
    st.session_state.page = "home"
if "real_prob" not in st.session_state:
    st.session_state.real_prob = 0
if "fake_prob" not in st.session_state:
    st.session_state.fake_prob = 0

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="hamzab/roberta-fake-news-classification",
        top_k=None
    )

# ---------- HOME PAGE ----------
if st.session_state.page == "home":
    st.title("📰 Fake News Detector - Current Affairs")
    st.write("**Model:** Pre-trained BERT (Fine-tuned for Fake News) | **Frontend:** Streamlit")

    text = st.text_area(
        "Paste Any Current News",
        height=200,
        placeholder="Paste full news article here... e.g. ISRO launches..."
    )

    if st.button("🔍 Check News", type="primary"):
        if text.strip() == "":
            st.warning("Paste news first")
        else:
            with st.spinner("Checking..."):
                classifier = load_model()
                result = classifier(text[:512])[0]
                scores = {r['label'].lower(): r['score'] for r in result}
                st.session_state.real_prob = scores.get('real', scores.get('label_1', 0))
                st.session_state.fake_prob = scores.get('fake', scores.get('label_0', 0))

            st.session_state.page = "result"
            st.rerun()

    st.info("Try: Paste any news from today - Indian news, ISRO, Cricket, Politics - it will work.")

# ---------- RESULT PAGE ----------
else:
    st.title("📰 Fake News Detector - Current Affairs")
    st.write("**Model:** Pre-trained BERT (Fine-tuned for Fake News) | **Frontend:** Streamlit")

    real_prob = st.session_state.real_prob
    fake_prob = st.session_state.fake_prob

    if real_prob > fake_prob:
        st.success(f"✅ REAL NEWS - {real_prob*100:.1f}%")
        st.progress(real_prob)
    else:
        st.error(f"❌ FAKE NEWS - {fake_prob*100:.1f}%")
        st.progress(fake_prob)

    st.caption(f"Real: {real_prob*100:.1f}% | Fake: {fake_prob*100:.1f}%")

    if st.button("⬅️ Back to Home", type="primary"):
        st.session_state.page = "home"
        st.rerun()
