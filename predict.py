import os
import logging
from html import escape

import joblib
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "model", "xgb_model.pkl")
)
FEATURES_PATH = os.environ.get(
    "FEATURES_PATH",
    os.path.join(BASE_DIR, "model", "features.pkl")
)
ULTRASOUND_MEDIANS_PATH = os.environ.get(
    "ULTRASOUND_MEDIANS_PATH",
    os.path.join(BASE_DIR, "model", "ultrasound_medians.pkl")
)
SHAP_EXPLAINER_PATH = os.environ.get(
    "SHAP_EXPLAINER_PATH",
    os.path.join(BASE_DIR, "model", "shap_explainer.pkl")
)
FEATURE_NAMES_OUT_PATH = os.environ.get(
    "FEATURE_NAMES_OUT_PATH",
    os.path.join(BASE_DIR, "model", "feature_names_out.pkl")
)

LOGGER = logging.getLogger(__name__)

MODEL_FEATURE_MAP = {
    "age_yrs": "Age (yrs)",
    "weight_kg": "Weight (Kg)",
    "height_cm": "Height(Cm)",
    "bmi": "BMI",
    "cycle_regular_irregular": "Cycle(R/I)",
    "cycle_length_days": "Cycle length(days)",
    "weight_gain_yn": "Weight gain(Y/N)",
    "hair_growth_yn": "hair growth(Y/N)",
    "skin_darkening_yn": "Skin darkening (Y/N)",
    "hair_loss_yn": "Hair loss(Y/N)",
    "pimples_yn": "Pimples(Y/N)",
    "fast_food_yn": "Fast food (Y/N)",
    "regular_exercise_yn": "Reg.Exercise(Y/N)",
    "fsh_miu_ml": "FSH(mIU/mL)",
    "lh_miu_ml": "LH(mIU/mL)",
    "fsh_lh_ratio": "FSH/LH",
    "amh_ng_ml": "AMH(ng/mL)",
    "tsh_miu_l": "TSH (mIU/L)",
    "prl_ng_ml": "PRL(ng/mL)",
    "follicle_no_l": "Follicle No. (L)",
    "follicle_no_r": "Follicle No. (R)",
    "avg_f_size_l_mm": "Avg. F size (L) (mm)",
    "avg_f_size_r_mm": "Avg. F size (R) (mm)",
    "endometrium_mm": "Endometrium (mm)",
}

MODEL_TO_UI_FEATURE_MAP = {model_name: ui_name for ui_name, model_name in MODEL_FEATURE_MAP.items()}

TARGET_LABELS = {
    0: "PCOS Negative",
    1: "PCOS Positive",
}

YES_NO_FEATURES = {
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
}

ULTRASOUND_FEATURES = [
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)",
    "Endometrium (mm)",
]

ALLOWED_SELECT_VALUES = {
    "Cycle(R/I)": {"2", "4"},
}

for feature in YES_NO_FEATURES:
    ALLOWED_SELECT_VALUES[feature] = {"0", "1"}


def load_artifacts():
    model_path = os.path.abspath(os.environ.get("MODEL_PATH", MODEL_PATH))
    features_path = os.path.abspath(os.environ.get("FEATURES_PATH", FEATURES_PATH))

    LOGGER.info("Loading prediction artifacts")
    LOGGER.info("MODEL_PATH=%s", model_path)
    LOGGER.info("FEATURES_PATH=%s", features_path)
    LOGGER.info("MODEL_PATH exists=%s", os.path.exists(model_path))
    LOGGER.info("FEATURES_PATH exists=%s", os.path.exists(features_path))

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Features not found at {features_path}")

    try:
        model = joblib.load(model_path)
        feature_columns = joblib.load(features_path)

        if not isinstance(feature_columns, list) or not feature_columns:
            raise ValueError("Saved features list is invalid or empty.")
    except Exception:
        LOGGER.exception(
            "Failed to load prediction artifacts from MODEL_PATH=%s FEATURES_PATH=%s",
            model_path,
            features_path,
        )
        raise

    return model, feature_columns


def load_ultrasound_medians():
    ultrasound_medians_path = os.path.abspath(
        os.environ.get("ULTRASOUND_MEDIANS_PATH", ULTRASOUND_MEDIANS_PATH)
    )

    LOGGER.info("ULTRASOUND_MEDIANS_PATH=%s", ultrasound_medians_path)
    LOGGER.info("ULTRASOUND_MEDIANS_PATH exists=%s", os.path.exists(ultrasound_medians_path))

    if not os.path.exists(ultrasound_medians_path):
        raise FileNotFoundError(f"Ultrasound medians not found at {ultrasound_medians_path}")

    try:
        ultrasound_medians = joblib.load(ultrasound_medians_path)
        if not isinstance(ultrasound_medians, dict):
            raise ValueError("Saved ultrasound medians are invalid.")
    except Exception:
        LOGGER.exception(
            "Failed to load ultrasound medians from ULTRASOUND_MEDIANS_PATH=%s",
            ultrasound_medians_path,
        )
        raise

    return ultrasound_medians


def load_shap_explainer():
    shap_explainer_path = os.path.abspath(
        os.environ.get("SHAP_EXPLAINER_PATH", SHAP_EXPLAINER_PATH)
    )
    feature_names_out_path = os.path.abspath(
        os.environ.get("FEATURE_NAMES_OUT_PATH", FEATURE_NAMES_OUT_PATH)
    )

    LOGGER.info("SHAP_EXPLAINER_PATH=%s", shap_explainer_path)
    LOGGER.info("FEATURE_NAMES_OUT_PATH=%s", feature_names_out_path)
    LOGGER.info("SHAP_EXPLAINER_PATH exists=%s", os.path.exists(shap_explainer_path))
    LOGGER.info("FEATURE_NAMES_OUT_PATH exists=%s", os.path.exists(feature_names_out_path))

    if not os.path.exists(shap_explainer_path):
        raise FileNotFoundError(f"SHAP explainer not found at {shap_explainer_path}")
    if not os.path.exists(feature_names_out_path):
        raise FileNotFoundError(f"Processed feature names not found at {feature_names_out_path}")

    try:
        explainer = joblib.load(shap_explainer_path)
        feature_names_out = joblib.load(feature_names_out_path)

        if not isinstance(feature_names_out, list) or not feature_names_out:
            raise ValueError("Saved processed feature names are invalid or empty.")
    except Exception:
        LOGGER.exception(
            "Failed to load SHAP artifacts from SHAP_EXPLAINER_PATH=%s FEATURE_NAMES_OUT_PATH=%s",
            shap_explainer_path,
            feature_names_out_path,
        )
        raise

    return explainer, feature_names_out


def build_feature_specs(feature_columns):
    specs = []
    for feature in feature_columns:
        ui_name = MODEL_TO_UI_FEATURE_MAP.get(feature, feature)
        spec = {
            "name": ui_name,
            "label": feature,
            "type": "number",
            "step": "any",
            "required": True,
            "allowed_values": None,
        }

        if feature in YES_NO_FEATURES:
            spec["type"] = "select"
            spec["options"] = [
                {"label": "No", "value": "0"},
                {"label": "Yes", "value": "1"},
            ]
            spec["allowed_values"] = {"0", "1"}
        elif feature == "Cycle(R/I)":
            spec["type"] = "select"
            spec["options"] = [
                {"label": "Regular", "value": "2"},
                {"label": "Irregular", "value": "4"},
            ]
            spec["allowed_values"] = ALLOWED_SELECT_VALUES[feature]

        specs.append(spec)

    return specs


def validate_feature_contract(feature_columns, feature_specs):
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("Training feature list is missing or invalid.")

    spec_names = [spec.get("name") for spec in feature_specs]
    mapped_spec_names = [MODEL_FEATURE_MAP.get(name, name) for name in spec_names]

    if len(mapped_spec_names) != len(feature_columns):
        raise ValueError(
            "Feature mismatch detected: Flask feature spec count does not match training feature count."
        )

    if len(set(spec_names)) != len(spec_names):
        raise ValueError("Feature mismatch detected: duplicate Flask feature names found.")

    if len(set(mapped_spec_names)) != len(mapped_spec_names):
        raise ValueError("Feature mismatch detected: duplicate mapped feature names found.")

    if mapped_spec_names != feature_columns:
        missing_in_form = [name for name in feature_columns if name not in mapped_spec_names]
        extra_in_form = [name for name in mapped_spec_names if name not in feature_columns]
        raise ValueError(
            "Feature mismatch detected between training and inference. "
            f"Expected ordered features: {feature_columns}. "
            f"Received ordered features: {mapped_spec_names}. "
            f"Missing in form: {missing_in_form}. Extra in form: {extra_in_form}."
        )


def sanitize_text(value, max_length=120):
    if value is None:
        return ""
    return escape(str(value).strip())[:max_length]


def sanitize_email(value):
    return sanitize_text(value, max_length=254)


def build_feature_frame(
    form_data,
    feature_columns,
    feature_specs,
    ultrasound_medians,
    has_ultrasound=False,
):
    validate_feature_contract(feature_columns, feature_specs)

    spec_by_name = {spec["name"]: spec for spec in feature_specs}
    cleaned = {}
    mapped_row = {}

    allowed_extra_fields = {"has_ultrasound"}

    for ui_key in form_data.keys():
        if ui_key not in spec_by_name and ui_key not in feature_columns and ui_key not in allowed_extra_fields:
            raise ValueError(f"Unexpected field: {ui_key}")

    for feature in feature_columns:
        ui_name = MODEL_TO_UI_FEATURE_MAP.get(feature, feature)
        spec = spec_by_name.get(ui_name)
        if spec is None:
            raise ValueError(f"Missing field definition for '{feature}'.")

        if not has_ultrasound and feature in ULTRASOUND_FEATURES:
            if feature not in ultrasound_medians:
                raise ValueError(f"Missing ultrasound median for '{feature}'.")
            parsed_value = float(ultrasound_medians[feature])
            cleaned[feature] = str(parsed_value)
            cleaned[ui_name] = str(parsed_value)
            mapped_row[feature] = parsed_value
            continue

        raw_value = form_data.get(ui_name, form_data.get(feature, ""))
        value = raw_value.strip() if isinstance(raw_value, str) else raw_value

        if value in (None, ""):
            raise ValueError(f"Missing value for '{feature}'.")

        if spec["type"] == "number":
            try:
                parsed_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{feature}'.") from exc
        else:
            normalized = str(value)
            allowed_values = spec.get("allowed_values") or set()
            if normalized not in allowed_values:
                raise ValueError(f"Invalid categorical value for '{feature}'.")
            parsed_value = normalized

        mapped_row[feature] = parsed_value
        cleaned[feature] = str(value)
        cleaned[ui_name] = str(value)

    input_frame = pd.DataFrame([mapped_row])
    input_frame = input_frame[feature_columns]

    if input_frame.columns.tolist() != feature_columns:
        raise ValueError(
            "Feature mismatch detected: prediction input column order does not match the training feature order."
        )

    cleaned["has_ultrasound"] = "1" if has_ultrasound else "0"

    return input_frame, cleaned


def predict_pcos(model, input_frame):
    prediction = int(model.predict(input_frame)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_frame)[0]
        if len(probabilities) > 1:
            probability = float(probabilities[1])

    risk_score = round(probability, 4) if probability is not None else None
    risk_level = None
    risk_color = None

    if risk_score is not None:
        if risk_score < 0.30:
            risk_level = "Low Risk"
            risk_color = "green"
        elif risk_score < 0.60:
            risk_level = "Moderate Risk"
            risk_color = "orange"
        else:
            risk_level = "High Risk"
            risk_color = "red"

    return {
        "prediction": prediction,
        "label": TARGET_LABELS.get(prediction, str(prediction)),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "risk_color": risk_color,
    }


def compute_shap_values(model, explainer, input_frame, feature_names_out):
    preprocessor = model.named_steps["preprocessor"]
    transformed_input = preprocessor.transform(input_frame)

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    shap_values = explainer.shap_values(transformed_input)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    if hasattr(shap_values, "tolist"):
        shap_values = shap_values.tolist()

    row_values = shap_values[0]
    contributions = []

    for feature_name, shap_value in zip(feature_names_out, row_values):
        numeric_value = float(shap_value)
        contributions.append(
            {
                "feature": feature_name.replace("num__", "").replace("cat__", ""),
                "value": numeric_value,
                "direction": "positive" if numeric_value > 0 else "negative",
            }
        )

    contributions.sort(key=lambda item: abs(item["value"]), reverse=True)
    return contributions[:8]
