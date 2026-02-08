import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Page config
st.set_page_config(
    page_title="Naive Bayes Classifier",
    page_icon="🌸",
    layout="centered"
)

# ---------- CUSTOM CSS ----------
st.markdown(
    """
    <style>
    /* Reduce sidebar width */
    section[data-testid="stSidebar"] {
        width: 180px !important;
        background-color: #0f0f0f;
    }

    /* Main background */
    .stApp {
        background: radial-gradient(circle at top, #1a1a1a, #000000);
        color: white;
        overflow: hidden;
    }

    /* Glass card */
    .glass {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        margin-bottom: 20px;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #ff4b4b, #ff007f);
        color: white;
        border-radius: 25px;
        height: 3em;
        width: 100%;
        font-size: 16px;
        border: none;
        transition: 0.3s ease-in-out;
    }

    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0px 0px 20px #ff4b4b;
    }

    /* Floating bubbles */
    .bubble {
        position: fixed;
        bottom: -150px;
        background: rgba(255, 255, 255, 0.12);
        border-radius: 50%;
        animation: floatUp linear infinite;
        z-index: 0;
    }

    @keyframes floatUp {
        from {
            transform: translateY(0);
            opacity: 0.6;
        }
        to {
            transform: translateY(-120vh);
            opacity: 0;
        }
    }

    /* Hide Streamlit footer */
    footer {visibility: hidden;}
    </style>

    <!-- Bubble elements -->
    <div class="bubble" style="width:40px;height:40px;left:10%;animation-duration:18s;"></div>
    <div class="bubble" style="width:60px;height:60px;left:25%;animation-duration:22s;"></div>
    <div class="bubble" style="width:30px;height:30px;left:40%;animation-duration:15s;"></div>
    <div class="bubble" style="width:80px;height:80px;left:55%;animation-duration:26s;"></div>
    <div class="bubble" style="width:50px;height:50px;left:70%;animation-duration:20s;"></div>
    <div class="bubble" style="width:35px;height:35px;left:85%;animation-duration:17s;"></div>
    """,
    unsafe_allow_html=True
)

# ---------- APP CONTENT ----------
st.markdown("<h1 style='text-align:center;'>🌸 Naive Bayes Classifier</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center;'>Iris Dataset Prediction</h3>", unsafe_allow_html=True)

# Load dataset
iris = load_iris()
X = pd.DataFrame(
    iris.data,
    columns=[
        "Sepal Length (cm)",
        "Sepal Width (cm)",
        "Petal Length (cm)",
        "Petal Width (cm)"
    ]
)
y = iris.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Accuracy
accuracy = accuracy_score(y_test, model.predict(X_test))

# ---------- PERFORMANCE ----------
st.markdown('<div class="glass">', unsafe_allow_html=True)
st.subheader("📊 Model Performance")
st.write(f"**Accuracy:** {accuracy:.2f}")
st.markdown('</div>', unsafe_allow_html=True)

# ---------- PREDICTION ----------
st.markdown('<div class="glass">', unsafe_allow_html=True)
st.subheader("🔍 Predict Iris Flower")

sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
pl = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
pw = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

if st.button("✨ Predict"):
    input_df = pd.DataFrame(
        [[sl, sw, pl, pw]],
        columns=[
            "Sepal Length (cm)",
            "Sepal Width (cm)",
            "Petal Length (cm)",
            "Petal Width (cm)"
        ]
    )
    result = iris.target_names[model.predict(input_df)[0]]
    st.success(f"🌼 Predicted Class: **{result.upper()}**")

st.markdown('</div>', unsafe_allow_html=True)
