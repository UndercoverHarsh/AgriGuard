import json
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="AgriGuard", page_icon="🌿", layout="wide")
MODEL = Path("models/plant_disease_mobilenetv2.keras")
LABELS = Path("models/class_names.json")

st.markdown("""
<style>
.block-container{max-width:1150px;padding-top:2rem}
.hero{background:linear-gradient(120deg,#123d2a,#28734a);padding:28px;border-radius:18px;color:white}
.hero h1{color:white;margin:0}.hero p{color:#e5f4e9}
</style>
<div class="hero"><h1>🌿 AgriGuard</h1><p>Plant disease screening & soil-aware fertilizer guidance</p></div>
""", unsafe_allow_html=True)
st.caption("Student project prototype. Predictions are model outputs, not expert diagnosis.")

@st.cache_resource
def load_classifier():
    if not MODEL.exists() or not LABELS.exists():
        return None, None
    return tf.keras.models.load_model(MODEL), json.loads(LABELS.read_text())

model, classes = load_classifier()
disease_tab, soil_tab, about_tab = st.tabs(["🍃 Disease detection","🧪 Fertilizer guidance","ℹ️ About"])

with disease_tab:
    col1, col2 = st.columns(2)
    with col1:
        file = st.file_uploader("Upload a clear leaf image", type=["jpg","jpeg","png"])
        if file:
            image = Image.open(file).convert("RGB")
            st.image(image, caption="Uploaded leaf", use_container_width=True)
    with col2:
        st.subheader("Prediction")
        if model is None:
            st.warning("Trained model not found. Run the Colab notebook, then add both model files to the models/ folder.")
            st.code("models/plant_disease_mobilenetv2.keras\\nmodels/class_names.json")
        elif file:
            x = np.asarray(image.resize((224,224)), dtype=np.float32)
            x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
            prob = model.predict(x[None,...], verbose=0)[0]
            for i in np.argsort(prob)[::-1][:3]:
                st.write(f"**{classes[int(i)].replace('___',' — ').replace('_',' ')}** · {prob[i]*100:.1f}%")
            st.metric("Top prediction confidence", f"{prob.max()*100:.1f}%")
            st.info("Field photos may differ from PlantVillage training images. Confirm important diagnoses with an agricultural expert.")
        else:
            st.info("Upload a leaf image to run the trained classifier.")

with soil_tab:
    st.subheader("Soil-based fertilizer guidance")
    st.write("This module uses transparent example rules; it is not a trained fertilizer ML model.")
    a,b,c = st.columns(3)
    n = a.number_input("Nitrogen (N)",0.0,500.0,40.0)
    p = b.number_input("Phosphorus (P)",0.0,500.0,30.0)
    k = c.number_input("Potassium (K)",0.0,500.0,35.0)
    d,e = st.columns(2)
    ph = d.number_input("Soil pH",0.0,14.0,6.5,0.1)
    moisture = e.slider("Soil moisture (%)",0,100,45)
    if st.button("Generate guidance", type="primary"):
        tips=[]
        if n<40: tips.append("Nitrogen is below this demo threshold; verify soil-test units and crop needs before selecting a nitrogen source.")
        if p<25: tips.append("Phosphorus is below this demo threshold; confirm crop requirements and local soil-test recommendations.")
        if k<25: tips.append("Potassium is below this demo threshold; confirm crop requirements and local soil-test recommendations.")
        if ph<5.5: tips.append("Soil is acidic by pH. Seek local soil-lab advice before considering lime.")
        elif ph>7.5: tips.append("Soil is alkaline by pH. Check micronutrient availability with local guidance.")
        if moisture<25: tips.append("Moisture is low; assess irrigation before fertilizer application.")
        elif moisture>80: tips.append("Moisture is high; check drainage and avoid waterlogging.")
        if not tips: tips.append("No demo threshold was triggered. Follow crop-specific soil-test advice and balanced nutrient management.")
        for t in tips: st.write("• "+t)
        st.caption("Illustrative thresholds only; not calibrated for a crop, soil-test method, or region.")

with about_tab:
    st.subheader("Project overview")
    st.markdown("""
- **Disease classifier:** MobileNetV2 transfer learning on the 38-class PlantVillage dataset.
- **Fertilizer guidance:** transparent example rules using N, P, K, pH and moisture.
- **Limitations:** PlantVillage contains controlled-condition images. A held-out PlantVillage score does not prove field accuracy. Fertilizer decisions require crop-specific soil testing and local agronomic advice.
""")
    st.write("Model status:", "Trained model loaded" if model is not None else "Waiting for trained model")
