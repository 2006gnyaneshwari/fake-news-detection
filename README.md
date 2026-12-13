# 📰 Fake News Detection using CNN

**Frontend:** Streamlit
**Backend:** Python + TensorFlow + Keras
**Model:** CNN (Embedding → Conv1D → MaxPooling → Dense)

## How to Run
1. `pip install -r requirements.txt`
2. `python train_cnn.py` - Trains CNN, creates cnn_fake_news.h5
3. `streamlit run app.py` - Opens app in browser

## How it Works
CNN scans news for fake phrases like "you won't believe", "shocking" using Conv1D filters.
MaxPooling keeps strongest pattern and Dense layer decides Fake / Real.

## Accuracy
~95% on Fake and Real News Dataset (Kaggle)