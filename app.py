from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

st.set_page_config(
    page_title="Twitter Bot Detection",
    page_icon="🤖",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.22) 0%, transparent 45%),
            radial-gradient(circle at 85% 25%, rgba(99, 102, 241, 0.22) 0%, transparent 42%),
            linear-gradient(135deg, #0b1021 0%, #151e3d 55%, #0f2438 100%);
        color: #f8fafc;
    }
    [data-testid="stWidgetLabel"] p, h1, h2, h3, h4 {
        color: #f8fafc !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #4f46e5 100%);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 10px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = Path(__file__).resolve().parent / "Training_Data_Files" / "TrainingData.csv"


@st.cache_resource
def load_and_train():
    df = pd.read_csv(DATA_PATH, sep="\t")
    X = df[["Rf", "Url", "User_mention"]].values
    le = LabelEncoder()
    y = le.fit_transform(df["Label"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = SVC(kernel="linear", probability=True, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return df, model, le, acc


df, model, le, test_acc = load_and_train()

st.title("🤖 Twitter Bot Detection")
st.caption(
    f"Predict whether a Twitter/X account is a **Bot** or **Human** using profile & tweet ratio features "
    f"(Test Accuracy: **{test_acc * 100:.1f}%** on {len(df)} accounts)."
)

st.subheader("Enter Account Features")
col1, col2 = st.columns(2)
with col1:
    friends = st.number_input("Friends (Following)", min_value=0, value=390, step=10)
with col2:
    followers = st.number_input("Followers", min_value=0, value=160, step=10)

default_rf = (followers / (friends + followers)) if (friends + followers) > 0 else 0.0
rf = st.slider(
    "Follower Ratio (Rf = Followers / (Friends + Followers))",
    min_value=0.0,
    max_value=1.0,
    value=float(round(default_rf, 4)),
    step=0.01,
)
url_ratio = st.number_input(
    "Average URLs per Tweet (Url)", min_value=0.0, max_value=10.0, value=0.2, step=0.05
)
mention_ratio = st.number_input(
    "Average User Mentions per Tweet (User_mention)",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    step=0.05,
)

if st.button("🔍 Detect Bot or Human", use_container_width=True):
    features = np.array([[rf, url_ratio, mention_ratio]])
    pred_idx = model.predict(features)[0]
    probs = model.predict_proba(features)[0]
    label = str(le.inverse_transform([pred_idx])[0]).lower()
    confidence = float(probs[pred_idx]) * 100

    if label == "bot":
        st.error(f"🤖 Prediction: **BOT** (Confidence: **{confidence:.1f}%**)")
    else:
        st.success(f"👤 Prediction: **HUMAN** (Confidence: **{confidence:.1f}%**)")

st.divider()
with st.expander("📊 View Sample Training Data"):
    st.dataframe(df.head(15), use_container_width=True)
