"""
Predictive Maintenance — Web App (v2, DecisionTreeClassifier + SHAP)
=====================================================================
Loads the trained scikit-learn pipeline (model.pkl) with joblib, serves an
interactive HTML form, predicts machine failure probability, and explains
*why* using shap.TreeExplainer — the standard explainable-AI method for
tree-based models.

Run:
    pip install -r requirements.txt
    python main.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

try:
    import shap
except ImportError as e:
    raise ImportError(
        "The 'shap' package is required for explanations in this version "
        "of the app. Install it with:  pip install shap"
    ) from e

# sklearn will warn if model.pkl was saved with a different sklearn version
# than the one installed here. It still works correctly — we just silence
# the noisy warning so it doesn't clutter the console.
warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Paths (os module) — resolved relative to this file so the app works no
# matter which directory you launch it from.
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PIPELINE_PATH = os.path.join(BASE_DIR, "pipeline.pkl")
BACKGROUND_PATH = os.path.join(BASE_DIR, "background_sample.csv")

app = Flask(__name__)

# --------------------------------------------------------------------------
# Load the trained model with joblib
# --------------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Could not find model.pkl at: {MODEL_PATH}")   

model = joblib.load(MODEL_PATH)

# pipeline.pkl (as supplied) only contains a reference to the sklearn
# Pipeline *class*, not a fitted pipeline object, so it can't be used to
# transform data. We still load it with joblib (as requested) and check it,
# but fall back safely to model.pkl — which already IS a fitted
# Pipeline(preprocessor -> classifier) — for all real work.
_pipeline_obj = None
if os.path.exists(PIPELINE_PATH):
    try:
        _pipeline_obj = joblib.load(PIPELINE_PATH)
    except Exception:
        _pipeline_obj = None

if not hasattr(_pipeline_obj, "steps"):
    print(
        "[startup] pipeline.pkl does not contain a fitted pipeline "
        "(it only references the sklearn Pipeline class). "
        "Using model.pkl for preprocessing + prediction instead."
    )

if not hasattr(model, "named_steps") or "preprocessor" not in model.named_steps:
    raise RuntimeError("model.pkl is not a Pipeline with a 'preprocessor' step.")

PREPROCESSOR = model.named_steps["preprocessor"]
CLASSIFIER = model.named_steps["classifier"]
FEATURE_NAMES_OUT = list(PREPROCESSOR.get_feature_names_out())

if not hasattr(CLASSIFIER, "predict_proba"):
    raise RuntimeError("Loaded classifier has no predict_proba — expected a classifier.")

# Which column position holds the probability of "failure" (class 1)?
CLASS_LABELS = list(CLASSIFIER.classes_)
FAILURE_CLASS_INDEX = CLASS_LABELS.index(1) if 1 in CLASS_LABELS else 1

# --------------------------------------------------------------------------
# Feature schema (matches what the pipeline's ColumnTransformer expects)
# --------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "UDI",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_FEATURES = ["Type"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Friendly labels + guidance shown in the UI (also used to build explanation
# sentences). Min/mean/max come from the training dataset (10,000 rows) so
# the user knows what a "normal" value looks like.
FIELD_GUIDE = {
    "Air temperature [K]": {
        "label": "Air Temperature",
        "unit": "K",
        "min": 295.3, "mean": 300.0, "max": 304.5,
        "help": "Ambient air temperature around the machine, in Kelvin. "
                "Typical operating range is about 295–305 K.",
        "step": 0.1,
    },
    "Process temperature [K]": {
        "label": "Process Temperature",
        "unit": "K",
        "min": 305.7, "mean": 310.0, "max": 313.8,
        "help": "Internal process temperature, in Kelvin. Usually runs "
                "roughly 10 K above air temperature.",
        "step": 0.1,
    },
    "Rotational speed [rpm]": {
        "label": "Rotational Speed",
        "unit": "rpm",
        "min": 1168, "mean": 1539, "max": 2886,
        "help": "Spindle rotation speed in revolutions per minute. "
                "Normal range is roughly 1200–2900 rpm.",
        "step": 1,
    },
    "Torque [Nm]": {
        "label": "Torque",
        "unit": "Nm",
        "min": 3.8, "mean": 40.0, "max": 76.6,
        "help": "Rotational force applied by the tool, in Newton-metres. "
                "Typical range is about 4–77 Nm.",
        "step": 0.1,
    },
    "Tool wear [min]": {
        "label": "Tool Wear",
        "unit": "min",
        "min": 0, "mean": 108, "max": 253,
        "help": "Cumulative minutes the current tool has been in use. "
                "Higher values mean a more worn tool.",
        "step": 1,
    },
}

TYPE_GUIDE = {
    "L": "Low quality variant (most common, ~60% of products)",
    "M": "Medium quality variant (~30% of products)",
    "H": "High quality variant (~10% of products)",
}

# Default UDI: not a physical sensor reading (just a row identifier the
# model happened to be trained with), so the UI auto-fills it rather than
# asking the user to guess.
DEFAULT_UDI = 5000


# --------------------------------------------------------------------------
# SHAP explainer — built once at startup against a small background sample
# so shap values are returned in *probability* units (directly comparable
# to predict_proba), which is the easiest to explain in plain language.
# --------------------------------------------------------------------------
def _load_background():
    if os.path.exists(BACKGROUND_PATH):
        bg_raw = pd.read_csv(BACKGROUND_PATH)[ALL_FEATURES]
    else:
        # Fallback if background_sample.csv wasn't shipped: build a single
        # "typical" row from the field guide means so the app still starts.
        print(
            f"[startup] background_sample.csv not found at {BACKGROUND_PATH}; "
            "falling back to a single typical-value row for the SHAP "
            "background (explanations will still work, just less precise)."
        )
        row = {
            f: [FIELD_GUIDE[f]["mean"] if f in FIELD_GUIDE else DEFAULT_UDI]
            for f in NUMERIC_FEATURES
        }
        row["Type"] = ["M"]
        bg_raw = pd.DataFrame(row)[ALL_FEATURES]
    return PREPROCESSOR.transform(bg_raw)


_background_transformed = _load_background()

EXPLAINER = shap.TreeExplainer(
    CLASSIFIER,
    data=_background_transformed,
    model_output="probability",
    feature_perturbation="interventional",
)


def _extract_failure_shap(shap_raw, expected_raw):
    """
    Normalize shap.TreeExplainer's output across shap versions/formats into
    a flat (n_features,) array of contributions to the FAILURE (class 1)
    probability, plus the matching scalar base value.
    """
    # shap_values(): list of per-class arrays (older API), or a single
    # ndarray with shape (n_samples, n_features) / (n_samples, n_features,
    # n_classes) depending on the shap version.
    if isinstance(shap_raw, list):
        sv = np.asarray(shap_raw[FAILURE_CLASS_INDEX])[0]
    else:
        sv = np.asarray(shap_raw)
        if sv.ndim == 3:
            sv = sv[0, :, FAILURE_CLASS_INDEX]
        else:
            sv = sv[0]

    if isinstance(expected_raw, (list, np.ndarray)) and np.ndim(expected_raw) > 0:
        base = float(np.asarray(expected_raw).reshape(-1)[FAILURE_CLASS_INDEX])
    else:
        base = float(expected_raw)

    return sv, base


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def build_input_row(payload: dict) -> pd.DataFrame:
    """Turn the JSON payload from the form into a single-row DataFrame with
    exactly the columns/order the pipeline was trained on."""
    row = {}
    for feat in NUMERIC_FEATURES:
        if feat == "UDI":
            row[feat] = [float(payload.get(feat, DEFAULT_UDI))]
        else:
            if feat not in payload or payload[feat] in (None, ""):
                raise ValueError(f"Missing value for '{FIELD_GUIDE[feat]['label']}'")
            row[feat] = [float(payload[feat])]

    ptype = payload.get("Type", "M")
    if ptype not in TYPE_GUIDE:
        raise ValueError("Type must be one of L, M, H")
    row["Type"] = [ptype]

    return pd.DataFrame(row)[ALL_FEATURES]


def explain_prediction(x_row: pd.DataFrame):
    """Run SHAP's TreeExplainer on this one input and return per-feature
    contributions to the predicted failure probability, plus the base rate."""
    x_transformed = PREPROCESSOR.transform(x_row)
    if hasattr(x_transformed, "toarray"):
        x_transformed = x_transformed.toarray()

    shap_raw = EXPLAINER.shap_values(x_transformed)
    sv, base_value = _extract_failure_shap(shap_raw, EXPLAINER.expected_value)

    # Collapse one-hot "cat__Type_H/L/M" columns back into a single "Type"
    # contribution, and strip the "num__" prefix, so the explanation talks
    # about the same feature names the user entered.
    friendly_contrib = {}
    for name, val in zip(FEATURE_NAMES_OUT, sv):
        if name.startswith("num__"):
            key = name[len("num__"):]
        elif name.startswith("cat__Type_"):
            key = "Type"
        else:
            key = name
        friendly_contrib[key] = friendly_contrib.get(key, 0.0) + float(val)

    return friendly_contrib, base_value


def describe_value(feature: str, value: float) -> str:
    """Say whether a numeric reading is low / typical / high vs. training data."""
    g = FIELD_GUIDE.get(feature)
    if not g:
        return ""
    span = g["max"] - g["min"]
    if span <= 0:
        return "typical"
    pos = (value - g["min"]) / span
    if pos < 0.25:
        return "on the low side"
    if pos > 0.75:
        return "on the high side"
    return "within the typical range"



# UDI is just an internal row identifier the model was trained with — not a
# physical reading the user can act on — so it's excluded from the
# human-facing explanation even though SHAP still computes a value for it.
EXPLANATION_EXCLUDED_FEATURES = {"UDI"}


def build_explanation_text(contributions: dict, inputs: dict, prediction_label: str):
    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top = [
        (f, c) for f, c in ranked
        if abs(c) > 1e-6 and f not in EXPLANATION_EXCLUDED_FEATURES
    ][:5]

    factors = []
    for feature, contrib in top:
        direction = "increased" if contrib > 0 else "decreased"
        if feature == "Type":
            detail = f"Product type was set to '{inputs.get('Type')}'"
        elif feature in FIELD_GUIDE:
            val = inputs.get(feature)
            detail = (
                f"{FIELD_GUIDE[feature]['label']} was {val} "
                f"{FIELD_GUIDE[feature]['unit']} "
                f"({describe_value(feature, float(val))})"
            )
        else:
            detail = feature

        factors.append({
            "feature": feature,
            "label": FIELD_GUIDE.get(feature, {}).get("label", feature),
            "contribution": round(contrib, 4),
            "direction": direction,
            "detail": detail,
            "sentence": f"{detail} — this {direction} the failure risk "
                        f"(SHAP contribution {contrib:+.3f}).",
        })

    if not factors:
        summary = (
            "All inputs are close to the model's baseline pattern, so no "
            "single factor stands out."
        )
    else:
        lead = factors[0]
        summary = (
            f"The model predicts {prediction_label.lower()}, driven mainly by: "
            f"{lead['detail']}."
        )

    return factors, summary


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        field_guide=FIELD_GUIDE,
        type_guide=TYPE_GUIDE,
        default_udi=DEFAULT_UDI,
    )


@app.route("/api/meta")
def api_meta():
    """Machine-readable version of the same guidance, for the JS front end."""
    return jsonify({
        "field_guide": FIELD_GUIDE,
        "type_guide": TYPE_GUIDE,
        "default_udi": DEFAULT_UDI,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True, silent=True) or {}

    try:
        x_row = build_input_row(payload)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        x_transformed = PREPROCESSOR.transform(x_row)
        proba = CLASSIFIER.predict_proba(x_transformed)[0]
        risk_score = float(proba[FAILURE_CLASS_INDEX])
        contributions, base_value = explain_prediction(x_row)
    except Exception as e:  # pragma: no cover - defensive
        return jsonify({"error": f"Prediction failed: {e}"}), 500

    will_fail = risk_score >= 0.5
    prediction_label = "Machine Failure Likely" if will_fail else "Machine Operating Normally"

    factors, summary = build_explanation_text(contributions, payload, prediction_label)

    return jsonify({
        "prediction_label": prediction_label,
        "will_fail": will_fail,
        "risk_score": round(risk_score, 4),
        "base_value": round(base_value, 4),
        "top_factors": factors,
        "summary": summary,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
