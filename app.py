import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector - Current Affairs")
st.write("**Model:** BERT Fine-tuned for Fake News Detection | **Frontend:** Streamlit")

@st.cache_resource
def load_model():
    # Real model trained on Fake News dataset
    return pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-fake-news-detection")

classifier = load_model()

text = st.text_area("Paste Any Current News", height=200, placeholder="Paste full news article here...")

if st.button("🔍 Check News", type="primary"):
    if text.strip() == "":
        st.warning("Paste news first")
    else:
        with st.spinner("Checking..."):
            result = classifier(text[:512])[0]
            # This model: LABEL_0 = Reliable (Real), LABEL_1 = Fake
            label = result['label']
            score = result['score']

            if label == "LABEL_1":
                st.error(f"❌ FAKE NEWS - {score*100:.1f}%")
                st.progress(score)
            else:
                st.success(f"✅ REAL NEWS - {score*100:.1f}%")
                st.progress(score)
            st.caption(f"Model confidence: {score*100:.1f}% | Label: {label}")

st.info("Note: This model predicts based on learned patterns from training data, not live fact-checking. Please verify with trusted sources.")
