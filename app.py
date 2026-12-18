import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from src.predictor import DiseasePredictor

st.set_page_config(page_title="Plant Leaf Disease Detector", page_icon="🌿", layout="wide")

INFO = {
    "healthy": ("Healthy leaf",
                "Uniform green color with no distinct spots or lesions.",
                "Keep monitoring, prune for airflow, and water and fertilize in balance."),
    "rust": ("Cedar apple rust",
             "Bright yellow-orange spots on the upper leaf surface; small fungal structures may appear underneath.",
             "Remove nearby juniper or cedar trees if possible, choose resistant varieties, and follow local fungicide guidance."),
    "scab": ("Apple scab",
             "Olive-green to dark brown, velvety or scabby spots; badly affected leaves may yellow and drop.",
             "Rake and destroy fallen leaves, prune for airflow, choose resistant varieties, and follow local fungicide guidance."),
    "multiple_diseases": ("Multiple diseases",
                          "Signs of more than one disease on the same leaf.",
                          "Have the plant inspected by a plant pathologist, as the diseases may need different treatments."),
}
MODEL_KEYS = {"Random Forest": "random_forest", "SVM": "svm", "KNN": "knn"}
SETUPS = {"3 classes (healthy, rust, scab)": "3class",
          "4 classes (adds multiple diseases)": "4class"}


@st.cache_resource
def get_predictor(tag, key):
    return DiseasePredictor(f"models/{tag}_{key}.pkl", f"models/{tag}_config.json")


def probability_chart(probs, best):
    labels = [INFO[c][0] for c in probs]
    values = [probs[c] * 100 for c in probs]
    colors = ["#2e7d32" if c == best else "#9e9e9e" for c in probs]
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Model probability per class")
    for bar, v in zip(bars, values):
        ax.text(min(v + 1, 88), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


st.title("🌿 Plant Leaf Disease Detection")
st.caption("Traditional machine learning: handcrafted color and texture features with SVM, Random Forest or KNN.")

with st.sidebar:
    st.header("Settings")
    setup = st.selectbox("Classes", list(SETUPS))
    model_name = st.selectbox("Algorithm", list(MODEL_KEYS))
    st.info("Random Forest scored best on average in our 5-run evaluation.")

file = st.file_uploader("Upload an apple leaf photo", type=["jpg", "jpeg", "png"])

if file:
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read this image. Please upload a valid JPG or PNG.")
        st.stop()

    predictor = get_predictor(SETUPS[setup], MODEL_KEYS[model_name])
    with st.spinner("Extracting features and predicting..."):
        result = predictor.predict(img)

    name, symptoms, prevention = INFO[result["label"]]
    left, right = st.columns(2)
    with left:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_container_width=True)
    with right:
        st.subheader(f"Prediction: {name}")
        st.metric("Model confidence", f"{result['confidence'] * 100:.1f}%")
        if result["confidence"] < 0.60:
            st.warning("Low confidence. The model is unsure, so treat this result with caution.")
        st.pyplot(probability_chart(result["probabilities"], result["label"]))
    st.markdown(f"**Symptoms:** {symptoms}")
    st.markdown(f"**Prevention:** {prevention}")
    st.caption("Probabilities are model estimates, not guarantees. Confirm with an expert before treating a crop.")
else:
    st.write("Upload a leaf image to get a prediction.")
