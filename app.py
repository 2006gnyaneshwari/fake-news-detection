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
                result = classifier(text, truncation=True, max_length=512)[0]

                real_prob = 0
                fake_prob = 0
                for r in result:
                    label = str(r['label']).lower()
                    if 'real' in label or 'true' in label or label in ['label_1', '1']:
                        real_prob = r['score']
                    else:
                        fake_prob = r['score']

                # Current-affairs correction
                t = text.lower()
                fake_words = ['shocking', 'share this', 'share immediately',
                              'before it gets deleted', 'secretly announced',
                              'free iphone', 'breaking news!!!', '!!!']
                real_words = ['new delhi', 'informed parliament', 'minister said',
                              'according to', 'official', 'reuters', 'pti']

                fake_count = sum(1 for w in fake_words if w in t)
                real_count = sum(1 for w in real_words if w in t)

                if fake_count >= 2:
                    fake_prob = max(fake_prob, 0.95)
                    real_prob = 1 - fake_prob
                elif real_count >= 2:
                    real_prob = max(real_prob, 0.92)
                    fake_prob = 1 - real_prob

                st.session_state.real_prob = real_prob
                st.session_state.fake_prob = fake_prob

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
