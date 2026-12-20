from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import torch
from PIL import Image
import cv2

from torchvision import models
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops


BASE = Path(__file__).resolve().parent
TARGETS = ["pH", "Turbidity", "BOD", "COD"]
VERSIONS = [f"V{i}" for i in range(2, 11)]
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def target_key(target):
    return target.lower()


def model_path(version, target):
    key = target_key(target)

    if version == "V2":
        return BASE / "wastewater_v2_models" / target / "model.keras"

    if version in ["V3", "V4", "V5", "V6"]:
        return (
            BASE / f"Wastewater_Model_{version}"
            / "models" / target / "best_model.joblib"
        )

    return (
        BASE / f"Wastewater_Model_{version}"
        / "models" / f"{key}_{version.lower()}.joblib"
    )


def metadata_path(version, target):
    if version == "V2":
        return BASE / "wastewater_v2_models" / target / "metadata.json"

    if version in ["V3", "V4", "V5", "V6"]:
        return (
            BASE / f"Wastewater_Model_{version}"
            / "models" / target / "metadata.json"
        )

    return None


def read_metadata(version, target):
    path = metadata_path(version, target)
    if path and path.exists():
        return json.loads(path.read_text())
    return {}


@lru_cache(maxsize=36)
def load_saved_model(version, target):
    path = model_path(version, target)

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    if version == "V2":
        return tf.keras.models.load_model(path, compile=False)

    return joblib.load(path)


# ---------------------------------------------------------
# V2: RAW RGB IMAGE -> KERAS MODEL
# ---------------------------------------------------------

def predict_v2(image, target):
    model = load_saved_model("V2", target)
    meta = read_metadata("V2", target)

    image = image.convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    batch = np.expand_dims(array, axis=0)

    scaled = float(model.predict(batch, verbose=0).reshape(-1)[0])

    transformed = (
        scaled * float(meta["target_std"])
        + float(meta["target_mean"])
    )

    if meta.get("transform") == "log1p":
        value = np.expm1(transformed)
    else:
        value = transformed

    if target != "pH":
        value = max(0.0, float(value))

    return float(value)


# ---------------------------------------------------------
# V3-V6: TENSORFLOW CNN FEATURE EXTRACTORS
# ---------------------------------------------------------

@lru_cache(maxsize=3)
def load_tf_feature_extractor(name):
    constructors = {
        "ResNet50": (
            tf.keras.applications.ResNet50,
            tf.keras.applications.resnet50.preprocess_input,
        ),
        "EfficientNetB0": (
            tf.keras.applications.EfficientNetB0,
            tf.keras.applications.efficientnet.preprocess_input,
        ),
        "MobileNetV2": (
            tf.keras.applications.MobileNetV2,
            tf.keras.applications.mobilenet_v2.preprocess_input,
        ),
    }

    if name not in constructors:
        raise ValueError(f"Unsupported feature extractor: {name}")

    constructor, preprocess = constructors[name]

    model = constructor(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )

    return model, preprocess


def extract_tf_features(image, extractor_name):
    model, preprocess = load_tf_feature_extractor(extractor_name)

    image = image.convert("RGB").resize(
        (224, 224),
        Image.Resampling.NEAREST,
    )

    array = np.asarray(image, dtype=np.float32)
    array = preprocess(array)
    batch = np.expand_dims(array, axis=0)

    features = model.predict(batch, verbose=0)

    return np.asarray(features, dtype=np.float32)


# ---------------------------------------------------------
# V7-V10: EXACT HYBRID FEATURE EXTRACTION
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def load_torch_feature_extractors():
    res_weights = models.ResNet50_Weights.DEFAULT
    eff_weights = models.EfficientNet_B0_Weights.DEFAULT

    resnet = models.resnet50(weights=res_weights)
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(DEVICE).eval()

    efficientnet = models.efficientnet_b0(weights=eff_weights)
    efficientnet.classifier = torch.nn.Identity()
    efficientnet = efficientnet.to(DEVICE).eval()

    return (
        resnet,
        efficientnet,
        res_weights.transforms(),
        eff_weights.transforms(),
    )


def handcrafted_features(image):
    rgb = np.array(
        image.resize((224, 224)).convert("RGB")
    )

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    features = []

    for space in [rgb, hsv, lab]:
        for channel in range(3):
            values = space[:, :, channel].ravel()

            features.extend([
                np.mean(values),
                np.std(values),
                np.median(values),
                np.percentile(values, 10),
                np.percentile(values, 90),
            ])

            hist, _ = np.histogram(
                values, bins=16, range=(0, 256)
            )
            hist = hist / max(hist.sum(), 1)
            features.extend(hist)

    lbp = local_binary_pattern(
        gray, 8, 1, method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(), bins=10, range=(0, 10)
    )
    features.extend(hist / max(hist.sum(), 1))

    quantized = (gray // 16).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1, 3],
        angles=[0, np.pi / 2],
        levels=16,
        symmetric=True,
        normed=True,
    )

    for prop in [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    ]:
        features.extend(graycoprops(glcm, prop).ravel())

    result = np.asarray(features, dtype=np.float32)

    if result.shape != (223,):
        raise ValueError(
            f"Handcrafted feature count mismatch: {result.shape}"
        )

    return result


def extract_hybrid_features(image):
    resnet, efficientnet, res_transform, eff_transform = (
        load_torch_feature_extractors()
    )

    image = image.convert("RGB")

    res_input = res_transform(image).unsqueeze(0).to(DEVICE)
    eff_input = eff_transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        res_features = resnet(res_input).cpu().numpy().ravel()
        eff_features = efficientnet(eff_input).cpu().numpy().ravel()

    manual_features = handcrafted_features(image)

    combined = np.concatenate([
        res_features,
        eff_features,
        manual_features,
    ]).astype(np.float32)

    if combined.shape != (3551,):
        raise ValueError(
            f"Hybrid feature count mismatch: {combined.shape}"
        )

    if not np.isfinite(combined).all():
        raise ValueError("Non-finite hybrid features detected.")

    return combined.reshape(1, -1)


# ---------------------------------------------------------
# V3-V6 PREDICTION
# ---------------------------------------------------------

def predict_v3_to_v6(version, image, target):
    model = load_saved_model(version, target)
    metadata = read_metadata(version, target)

    extractor = metadata.get("feature_extractor")

    if not extractor:
        raise ValueError(
            f"{version} {target}: feature_extractor missing in metadata"
        )

    features = extract_tf_features(image, extractor)

    # Saved Pipeline / TransformedTargetRegressor handles its
    # own target inverse transformation.
    prediction = model.predict(features)
    value = float(np.asarray(prediction).reshape(-1)[0])

    if target != "pH":
        value = max(0.0, value)

    return value


# ---------------------------------------------------------
# V7-V10 PREDICTION
# ---------------------------------------------------------

def predict_v7_to_v10(version, image, target):
    saved = load_saved_model(version, target)
    features = extract_hybrid_features(image)

    if version == "V9":
        # V9 stores a dictionary containing its fitted pipeline.
        model = saved["model"]
        prediction = float(
            np.asarray(model.predict(features)).reshape(-1)[0]
        )

        if saved.get("log_transform", False):
            prediction = float(np.expm1(prediction))

    else:
        # V7, V8 and V10 saved estimators handle their own
        # transformations, including TransformedTargetRegressor.
        prediction = float(
            np.asarray(saved.predict(features)).reshape(-1)[0]
        )

    if target != "pH":
        prediction = max(0.0, prediction)

    return prediction


# ---------------------------------------------------------
# PUBLIC PREDICTION FUNCTION
# ---------------------------------------------------------

def predict(version, target, image):
    if version not in VERSIONS:
        raise ValueError(f"Unknown model version: {version}")

    if target not in TARGETS:
        raise ValueError(f"Unknown water-quality parameter: {target}")

    if not isinstance(image, Image.Image):
        raise TypeError("Image must be a PIL Image.")

    image = image.convert("RGB")

    if version == "V2":
        value = predict_v2(image, target)

    elif version in ["V3", "V4", "V5", "V6"]:
        value = predict_v3_to_v6(version, image, target)

    else:
        value = predict_v7_to_v10(version, image, target)

    if not np.isfinite(value):
        raise ValueError("The model returned a non-finite prediction.")

    return float(value)


# ---------------------------------------------------------
# TEST METRICS LOADER
# ---------------------------------------------------------

METRIC_FILES = {
    "V2": "wastewater_v2_models/v2_test_metrics.csv",
    "V3": "Wastewater_Model_V3/results/v3_final_metrics.csv",
    "V4": "Wastewater_Model_V4/results/v4_cleaned_metrics.csv",
    "V5": "Wastewater_Model_V5/results/v5_final_metrics.csv",
    "V6": "Wastewater_Model_V6/results/v6_final_metrics.csv",
    "V7": "Wastewater_Model_V7/results/v7_final_metrics.csv",
    "V8": "Wastewater_Model_V8/results/v8_final_metrics.csv",
    "V9": "Wastewater_Model_V9/results/v9_final_metrics.csv",
    "V10": "Wastewater_Model_V10/results/v10_final_metrics.csv",
}


def get_metrics(version, target):
    path = BASE / METRIC_FILES[version]

    if not path.exists():
        return {}

    df = pd.read_csv(path)

    parameter_column = next(
        (c for c in ["Parameter", "parameter"] if c in df.columns),
        None,
    )

    if parameter_column is None:
        return {}

    matches = df[
        df[parameter_column].astype(str).str.lower()
        == target.lower()
    ]

    if matches.empty:
        return {}

    row = matches.iloc[0]

    def find_value(*names):
        for name in names:
            if name in row.index and pd.notna(row[name]):
                return float(row[name])
        return None

    return {
        "MAE": find_value("MAE", "test_mae"),
        "RMSE": find_value("RMSE", "test_rmse"),
        "R2": find_value("R2", "test_r2"),
        "Samples": find_value("Samples", "samples"),
        "Test Samples": find_value("test_samples", "Test_Samples"),
        "Regressor": (
            str(row["Regressor"])
            if "Regressor" in row.index
            else str(row["regressor"])
            if "regressor" in row.index
            else "Saved model"
        ),
    }


# ---------------------------------------------------------
# MODEL INVENTORY
# ---------------------------------------------------------

def check_model_inventory():
    results = []

    for version in VERSIONS:
        for target in TARGETS:
            path = model_path(version, target)

            results.append({
                "Version": version,
                "Parameter": target,
                "Model File": path.name,
                "Exists": path.exists(),
            })

    return pd.DataFrame(results)


