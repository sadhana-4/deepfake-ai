"""Streamlit interface for the CodTech Deepfake Detection Tool."""

import altair as alt
import pandas as pd
import streamlit as st

from detector import ROOT, MAX_BYTES, analyze, face_crop, load_image, session

st.set_page_config(page_title="Deepfake Detection Tool", page_icon="🔎", layout="centered")
st.title("Deepfake Detection Tool")
st.caption("CODTECH • DATA SCIENCE INTERNSHIP • TASK 01")
st.write("Screen a face image for patterns associated with face swaps. This demo analyzes only the largest frontal face it detects.")
st.warning("Educational research demo: Never use the score as proof or to make decisions about someone.")
st.caption("Use only photos you have permission to analyze. With the local setup, inference runs on your computer.")

example = st.toggle("Use the included sample photo", value=False)
upload = None if example else st.file_uploader("Select a JPEG, PNG, or WebP (up to 10 MiB)", type=["jpg", "jpeg", "png", "webp"])


@st.cache_resource
def get_model():
    return session()


if st.button("Analyze image", type="primary", disabled=not (example or upload)):
    try:
        data = (ROOT / "assets" / "astronaut.png").read_bytes() if example else upload.read(MAX_BYTES + 1)
        rgb = load_image(data)
        crop, count = face_crop(rgb)
        result = analyze(crop, count, get_model() if crop is not None else None)
        if crop is None:
            st.info("No frontal face detected. Try a clearer, front-facing photo. No score was produced.")
        else:
            st.image(crop, caption=f"Face sent to the model • {count} detected, largest analyzed", width=224)
            st.subheader(result.assessment)
            a, b = st.columns(2)
            a.metric("Face-swap model score", f"{result.model_score_face_swap:.1%}")
            b.metric("Unmanipulated model score", f"{result.model_score_real:.1%}")
            score_rows = pd.DataFrame(
                {"Class": ["Face swap", "Unmanipulated"],
                 "Score": [result.model_score_face_swap, result.model_score_real]}
            )
            chart = alt.Chart(score_rows).mark_bar(color="#5369df", cornerRadiusEnd=6).encode(
                x=alt.X("Score:Q", title="Model score", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                y=alt.Y("Class:N", title=None, sort=["Face swap", "Unmanipulated"]),
                tooltip=[alt.Tooltip("Class:N"), alt.Tooltip("Score:Q", format=".1%")],
            ).properties(height=90)
            st.altair_chart(chart)
            st.caption("Scores are not calibrated real-world probabilities. From above 35% to below 65% face-swap score, the demo abstains.")
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))

with st.expander("Model and limitations"):
    st.markdown(
        "[DeepfakeGuard V2 by Samson Siby](https://huggingface.co/Samson5827/deepfakeguard-v2) "
        "uses EfficientNetB0 trained on face crops from Celeb-DF v2. It can miss unseen face-swap "
        "techniques or react to camera and compression differences. Fully generated images, "
        "videos, and identity verification are out of scope. The checkpoint is for non-commercial research."
    )
