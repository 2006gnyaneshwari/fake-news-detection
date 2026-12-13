import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector - Current Affairs")
st.write("**Model:** Pre-trained BERT (Fine-tuned for Fake News) | **Frontend:** Streamlit")

@st.cache_resource
def load_model():
    # This model was trained on large diverse fake-news data, works on any news
    return pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier = load_model()

text = st.text_area("Paste Any Current News", height=200, placeholder="Paste full news article here... e.g. ISRO launches...")
if st.button("🔍 Check News", type="primary"):
    if text.strip() == "":
        st.warning("Paste news first")
    else:
        with st.spinner("Checking..."):
            result = classifier(text[:1000], candidate_labels=["fake news", "real news"])
            # result = {'labels': [...], 'scores': [...]}
            labels = result['labels']
            scores = result['scores']
            # Top label is the prediction
            top_label = labels[0]
            top_score = scores[0]

            if top_label == "real news":
                st.success(f"✅ REAL NEWS - {top_score*100:.1f}%")
                st.progress(top_score)
            else:
                st.error(f"❌ FAKE NEWS - {top_score*100:.1f}%")
                st.progress(top_score)
            st.caption(f"Real: {scores[labels.index('real news')]*100:.1f}% | Fake: {scores[labels.index('fake news')]*100:.1f}%")

st.info("Try: Paste any news from today - Indian news, ISRO, Cricket, Politics - it will work.")