import json
import os
import logging
import joblib
import pandas as pd
import shap

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "PCOS_data_without_infertility.xlsx")
SHEET_NAME = "Full_new"
TARGET_COLUMN = "PCOS (Y/N)"
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "model", "xgb_model.pkl")
FEATURES_SAVE_PATH = os.path.join(BASE_DIR, "model", "features.pkl")
SHAP_EXPLAINER_SAVE_PATH = os.path.join(BASE_DIR, "model", "shap_explainer.pkl")
FEATURE_NAMES_OUT_SAVE_PATH = os.path.join(BASE_DIR, "model", "feature_names_out.pkl")
KEEP_FEATURES = [
    "Age (yrs)", "Weight (Kg)", "Height(Cm)", "BMI",
    "Cycle(R/I)", "Cycle length(days)",
    "Weight gain(Y/N)", "hair growth(Y/N)",
    "Skin darkening (Y/N)", "Hair loss(Y/N)", "Pimples(Y/N)",
    "Fast food (Y/N)", "Reg.Exercise(Y/N)",
    "FSH(mIU/mL)", "LH(mIU/mL)", "FSH/LH",
    "AMH(ng/mL)", "TSH (mIU/L)", "PRL(ng/mL)",
    "Follicle No. (L)", "Follicle No. (R)",
    "Avg. F size (L) (mm)", "Avg. F size (R) (mm)",
    "Endometrium (mm)"
]
ULTRASOUND_FEATURES = [
    "Follicle No. (L)", "Follicle No. (R)",
    "Avg. F size (L) (mm)", "Avg. F size (R) (mm)",
    "Endometrium (mm)"
]


def load_dataset() -> pd.DataFrame:
    """Load the cleaned training dataset from the Excel workbook."""
    LOGGER.info("Loading dataset from: %s [sheet: %s]", DATA_PATH, SHEET_NAME)
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)

    df.columns = df.columns.map(lambda col: " ".join(str(col).split()))
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    df = df[df[TARGET_COLUMN].notna()].copy()

    object_columns = df.select_dtypes(include="object").columns
    for column in object_columns:
        normalized = df[column].astype(str).str.strip()
        normalized = normalized.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
        numeric_version = pd.to_numeric(normalized, errors="coerce")
        if numeric_version.notna().sum() == normalized.notna().sum():
            df[column] = numeric_version
        else:
            df[column] = normalized

    return df


def build_feature_matrix(df: pd.DataFrame):
    """Create filtered feature lists and training matrices."""
    feature_columns = [f for f in KEEP_FEATURES if f in df.columns]

    if not feature_columns:
        raise ValueError("No feature columns found from KEEP_FEATURES in the dataset.")

    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    valid_rows = y.notna()
    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    if not numeric_features and not categorical_features:
        raise ValueError("No usable numeric or categorical features found for training.")

    return X, y, feature_columns, numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features):
    """Build the preprocessing and training pipeline."""
    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main():
    df = load_dataset()
    ultrasound_medians = {
        col: float(df[col].median()) for col in ULTRASOUND_FEATURES if col in df.columns
    }

    LOGGER.info("Dataset shape: %s rows x %s columns", df.shape[0], df.shape[1])

    X, y, feature_columns, numeric_features, categorical_features = build_feature_matrix(df)

    LOGGER.info("Target column: %s", TARGET_COLUMN)
    LOGGER.info("Total features selected from KEEP_FEATURES: %s", len(feature_columns))
    LOGGER.info("Numeric features: %s", len(numeric_features))
    LOGGER.info("Categorical features: %s", len(categorical_features))
    LOGGER.info("Missing values by feature:\n%s", X.isna().sum().sort_values(ascending=False))
    LOGGER.info("Target distribution:\n%s", y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    LOGGER.info("Training set: %s samples", X_train.shape[0])
    LOGGER.info("Testing set: %s samples", X_test.shape[0])

    pipeline = build_pipeline(numeric_features, categorical_features)

    LOGGER.info("Running 5-Fold Cross Validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )
    LOGGER.info("Cross Validation Scores: %s", [f"{s:.4f}" for s in cv_scores])
    LOGGER.info("Mean CV Accuracy: %.2f%%", cv_scores.mean() * 100)
    LOGGER.info("Std CV Accuracy: %.2f%%", cv_scores.std() * 100)

    LOGGER.info("Training XGBoost model...")
    pipeline.fit(X_train, y_train)
    LOGGER.info("Training complete.")

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    LOGGER.info("Final Test Accuracy: %.2f%%", accuracy * 100)
    LOGGER.info("Confusion Matrix:\n%s", confusion_matrix(y_test, y_pred))
    LOGGER.info(
        "Classification Report:\n%s",
        classification_report(y_test, y_pred, target_names=["No PCOS", "PCOS"]),
    )

    cv_results = {
        "cv_scores": [round(float(s), 4) for s in cv_scores],
        "mean_accuracy": round(float(cv_scores.mean() * 100), 2),
        "std_accuracy": round(float(cv_scores.std() * 100), 2),
        "final_test_accuracy": round(float(accuracy * 100), 2),
    }
    cv_path = os.path.join(BASE_DIR, "model", "cv_results.json")
    with open(cv_path, "w") as f:
        json.dump(cv_results, f, indent=2)
    LOGGER.info("CV results saved to: %s", cv_path)

    joblib.dump(pipeline, MODEL_SAVE_PATH)
    joblib.dump(feature_columns, FEATURES_SAVE_PATH)
    joblib.dump(ultrasound_medians, os.path.join(BASE_DIR, "model", "ultrasound_medians.pkl"))
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    joblib.dump(explainer, SHAP_EXPLAINER_SAVE_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names_out = preprocessor.get_feature_names_out().tolist()
    joblib.dump(feature_names_out, FEATURE_NAMES_OUT_SAVE_PATH)

    LOGGER.info("Model saved to: %s", MODEL_SAVE_PATH)
    LOGGER.info("Feature list saved to: %s", FEATURES_SAVE_PATH)
    LOGGER.info("SHAP explainer saved to: %s", SHAP_EXPLAINER_SAVE_PATH)
    LOGGER.info("Processed feature names saved to: %s", FEATURE_NAMES_OUT_SAVE_PATH)
    LOGGER.info(
        "Ultrasound medians saved to: %s",
        os.path.join(BASE_DIR, "model", "ultrasound_medians.pkl"),
    )
    LOGGER.info("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
