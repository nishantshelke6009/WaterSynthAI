import streamlit as st
from PIL import Image
import pandas as pd
import traceback
import hashlib
import io

from prediction_engine import (
    predict,
    get_metrics,
    check_model_inventory,
    VERSIONS,
    TARGETS,
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WaterSynthAI",
    page_icon="💧",
    layout="wide",
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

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

.result-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce8ef;
    text-align: center;
}

.result-label {
    color: #536779;
    font-size: 16px;
    font-weight: 600;
}

.result-value {
    color: #087e8b;
    font-size: 27px;
    font-weight: 800;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<p class="main-title">💧 WaterSynthAI</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="subtitle">Multi-Version Wastewater Image-Based '
    'Water Quality Prediction System</p>',
    unsafe_allow_html=True,
)

st.divider()

# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ Prediction Settings")

    selected_version = st.selectbox(
        "Select Model Version",
        VERSIONS,
        index=8,
    )

    st.divider()

    st.markdown("### Model Collection")
    st.write("Model versions: V2 to V10")
    st.write("Water quality parameters: 4")
    st.write("Total saved models: 36")

    st.divider()

    st.markdown("### Parameters Predicted")

    for target in TARGETS:
        st.write(f"✓ {target}")

    st.divider()

    st.caption(
        "The selected model version is used to predict "
        "all four water quality parameters."
    )

# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("📷 Upload Wastewater Image")

left, right = st.columns([1, 1], gap="large")

with left:
    uploaded_file = st.file_uploader(
        "Choose a wastewater image",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear RGB image of a wastewater sample.",
    )

    image = None
    image_key = None

    if uploaded_file is not None:
        try:
            image_bytes = uploaded_file.getvalue()
            image_key = hashlib.sha256(image_bytes).hexdigest()

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded wastewater sample",
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Could not open image: {error}")

    else:
        st.info("Upload an image to begin prediction.")

with right:
    st.markdown("### Selected Configuration")

    st.markdown(f"**Model Version:** {selected_version}")

    st.markdown("**Prediction Type:** All Parameters")

    st.markdown("""
    The selected model version will analyse the uploaded image
    and generate predictions for:

    - pH
    - Turbidity
    - BOD
    - COD
    """)

    st.info(
        "One image + one model version = four parameter predictions."
    )

# --------------------------------------------------
# PREDICT ALL FOUR PARAMETERS
# --------------------------------------------------

st.divider()

st.subheader("🧪 Water Quality Prediction")

if st.button(
    "🔍 Predict All Parameters",
    type="primary",
    use_container_width=True,
    disabled=image is None,
):

    results = {}

    progress = st.progress(0)

    try:
        with st.spinner(
            f"Analysing image using {selected_version} models..."
        ):

            for index, target in enumerate(TARGETS):

                try:
                    prediction = predict(
                        selected_version,
                        target,
                        image,
                    )

                    results[target] = {
                        "status": "success",
                        "value": float(prediction),
                    }

                except Exception as error:
                    results[target] = {
                        "status": "error",
                        "message": str(error),
                    }

                progress.progress(
                    (index + 1) / len(TARGETS)
                )

        st.session_state["prediction_results"] = {
            "version": selected_version,
            "image_key": image_key,
            "results": results,
        }

    except Exception as error:
        st.error(f"Prediction process failed: {error}")

    finally:
        progress.empty()

# --------------------------------------------------
# DISPLAY ALL FOUR PREDICTIONS
# --------------------------------------------------

saved_prediction = st.session_state.get(
    "prediction_results"
)

if (
    saved_prediction
    and saved_prediction["version"] == selected_version
    and saved_prediction["image_key"] == image_key
):

    results = saved_prediction["results"]

    st.success(
        f"Prediction process completed for {selected_version}!"
    )

    st.markdown("### 📊 Predicted Water Quality Parameters")

    result_columns = st.columns(4)

    units = {
        "pH": "",
        "Turbidity": "dataset units",
        "BOD": "dataset units",
        "COD": "dataset units",
    }

    for index, target in enumerate(TARGETS):

        with result_columns[index]:

            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-label">{target}</div>',
                unsafe_allow_html=True,
            )

            if results[target]["status"] == "success":

                value = results[target]["value"]

                st.markdown(
                    f'<div class="result-value">'
                    f'{value:,.3f}</div>',
                    unsafe_allow_html=True,
                )

                if units[target]:
                    st.caption(units[target])

                st.success("Predicted")

            else:
                st.error("Prediction failed")

            st.markdown("</div>", unsafe_allow_html=True)

    # ----------------------------------------------
    # PREDICTION SUMMARY TABLE
    # ----------------------------------------------

    st.markdown("### 📋 Prediction Summary")

    summary_rows = []

    for target in TARGETS:

        if results[target]["status"] == "success":

            summary_rows.append({
                "Parameter": target,
                "Predicted Value": round(
                    results[target]["value"], 3
                ),
                "Status": "Successful",
            })

        else:

            summary_rows.append({
                "Parameter": target,
                "Predicted Value": "N/A",
                "Status": "Failed",
            })

    summary_df = pd.DataFrame(summary_rows)

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
    )


    # ----------------------------------------------
    # MODEL EVALUATION METRICS
    # ----------------------------------------------

    st.divider()

    st.markdown("### 📈 Model Evaluation Metrics")

    st.caption(
        "These metrics describe model evaluation performance. "
        "They are not measurements of the uploaded image."
    )

    metric_rows = []

    for target in TARGETS:

        try:
            metrics = get_metrics(
                selected_version,
                target,
            )

            if metrics:
                metric_rows.append({
                    "Parameter": target,
                    "MAE": (
                        round(metrics["MAE"], 3)
                        if metrics["MAE"] is not None
                        else "N/A"
                    ),
                    "RMSE": (
                        round(metrics["RMSE"], 3)
                        if metrics["RMSE"] is not None
                        else "N/A"
                    ),
                    "R²": (
                        round(metrics["R2"], 3)
                        if metrics["R2"] is not None
                        else "N/A"
                    ),
                })

            else:
                metric_rows.append({
                    "Parameter": target,
                    "MAE": "N/A",
                    "RMSE": "N/A",
                    "R²": "N/A",
                })

        except Exception:
            metric_rows.append({
                "Parameter": target,
                "MAE": "N/A",
                "RMSE": "N/A",
                "R²": "N/A",
            })

    metrics_df = pd.DataFrame(metric_rows)

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True,
    )


    # ----------------------------------------------
    # TECHNICAL ERRORS
    # ----------------------------------------------

    failed_targets = [
        target
        for target in TARGETS
        if results[target]["status"] == "error"
    ]

    if failed_targets:
        st.warning(
            "Some parameter predictions could not be completed."
        )

        for target in failed_targets:
            with st.expander(f"Technical error: {target}"):
                st.code(results[target]["message"])

# --------------------------------------------------
# MODEL INVENTORY
# --------------------------------------------------

st.divider()

with st.expander("📦 View All 36 Saved Models"):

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

# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.markdown("### ⚠️ Research Prototype Disclaimer")

st.warning(
    "These image-based predictions are experimental estimates "
    "from a limited research dataset. They are not laboratory "
    "measurements and must not be used for regulatory compliance, "
    "public-health or safety decisions, or real wastewater-treatment "
    "decisions. Confirm water quality using validated laboratory testing."
)

st.caption(
    "WaterSynthAI | Wastewater Research Project | "
    "Model Versions V2–V10"
)
```
