import streamlit as st
from PIL import Image
import pandas as pd
import traceback

from prediction_engine import (
    predict,
    get_metrics,
    check_model_inventory,
    VERSIONS,
    TARGETS,
)

st.set_page_config(
    page_title="WaterSynthAI",
    page_icon="💧",
    layout="wide",
)

st.markdown("""
<style>
.main {
    background-color: #f5f9fc;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #087e8b;
    margin-bottom: 0;
}
.subtitle {
    color: #536779;
    font-size: 16px;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce8ef;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">💧 WaterSynthAI</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Multi-Version Wastewater Image-Based '
    'Water Quality Prediction System</p>',
    unsafe_allow_html=True,
)

st.divider()

with st.sidebar:
    st.header("⚙️ Prediction Settings")

    selected_version = st.selectbox(
        "Select Model Version",
        VERSIONS,
        index=8,
    )

    selected_target = st.selectbox(
        "Select Water Quality Parameter",
        TARGETS,
    )

    st.divider()

    st.markdown("### Model Collection")
    st.write("Versions: V2 to V10")
    st.write("Parameters: 4")
    st.write("Saved models: 36")

    st.divider()

    st.caption(
        "All trained models are retained. "
        "Selecting a version loads its original saved model."
    )

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("📷 Upload Wastewater Image")

    uploaded_file = st.file_uploader(
        "Choose a wastewater image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear RGB image of a wastewater sample.",
    )

    if uploaded_file:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(
                image,
                caption="Uploaded wastewater sample",
                use_container_width=True,
            )
        except Exception as error:
            st.error(f"Could not open image: {error}")
            image = None
    else:
        image = None
        st.info("Upload an image to begin prediction.")

with right:
    st.subheader("🧪 Prediction")

    st.markdown(f"**Selected model:** {selected_version}")
    st.markdown(f"**Parameter:** {selected_target}")

    metrics = get_metrics(selected_version, selected_target)

    if metrics:
        st.markdown("#### Selected Model Evaluation")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "MAE",
            f"{metrics['MAE']:.3f}" if metrics["MAE"] is not None else "N/A",
        )
        m2.metric(
            "RMSE",
            f"{metrics['RMSE']:.3f}" if metrics["RMSE"] is not None else "N/A",
        )
        m3.metric(
            "R²",
            f"{metrics['R2']:.3f}" if metrics["R2"] is not None else "N/A",
        )

        st.caption(
            "These are evaluation metrics from the saved model's test results, "
            "not measurements of the uploaded image."
        )

    st.divider()

    if st.button(
        "🔍 Predict Water Quality",
        type="primary",
        use_container_width=True,
        disabled=image is None,
    ):
        try:
            with st.spinner(
                f"Loading {selected_version} {selected_target} model "
                "and analysing image..."
            ):
                result = predict(
                    selected_version,
                    selected_target,
                    image,
                )

            st.success("Prediction completed successfully!")

            unit = {
                "pH": "",
                "Turbidity": " (dataset units)",
                "BOD": " (dataset units)",
                "COD": " (dataset units)",
            }[selected_target]

            st.markdown("### Predicted Value")

            st.metric(
                label=f"{selected_target} Prediction",
                value=f"{result:,.3f}{unit}",
            )

            st.info(
                f"Prediction generated using {selected_version} "
                f"for {selected_target}."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
            with st.expander("Technical error details"):
                st.code(traceback.format_exc())

st.divider()

with st.expander("📊 View All 36 Saved Models"):
    inventory = check_model_inventory()

    st.dataframe(
        inventory,
        use_container_width=True,
        hide_index=True,
    )

    found = int(inventory["Exists"].sum())
    total = len(inventory)

    st.write(f"Model files found: **{found}/{total}**")

    if found == total:
        st.success("All 36 model files are present.")
    else:
        st.warning("Some model files are missing.")

st.divider()

st.markdown("### ⚠️ Research Prototype Disclaimer")
st.warning(
    "These image-based predictions are experimental estimates from a "
    "limited research dataset. They are not laboratory measurements and "
    "must not be used for regulatory compliance, public-health or safety "
    "decisions, or real wastewater-treatment decisions. Confirm water "
    "quality using validated laboratory testing."
)

st.caption("WaterSynthAI | Wastewater Research Project | Model Versions V2–V10")
