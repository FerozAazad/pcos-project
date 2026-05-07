from dotenv import load_dotenv
load_dotenv()

import logging
import os
import re
import secrets
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

from bson import ObjectId
from flask import Flask, flash, jsonify, redirect, render_template, render_template_string, request, session, url_for
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from jinja2 import TemplateNotFound

from database import (
    create_user,
    delete_user_account,
    get_all_predictions,
    get_all_users,
    get_system_stats,
    get_user_by_username,
    get_user_predictions,
    save_prediction,
    update_password_by_username,
    update_user_profile,
    verify_security_answer,
    verify_user,
)
from predict import (
    build_feature_frame,
    build_feature_specs,
    compute_shap_values,
    load_artifacts,
    load_shap_explainer,
    load_ultrasound_medians,
    predict_pcos,
    sanitize_text,
    validate_feature_contract,
)
from recommendations import generate_recommendations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_PATH = os.path.join(LOG_DIR, "app.log")
ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@pcos.com")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_]{3,30}$")

LOGGER = logging.getLogger("pcos_app")
limiter = Limiter(
    get_remote_address,
    default_limits=[],
    storage_uri="memory://",
)


def configure_logging():
    if LOGGER.handlers:
        return

    os.makedirs(LOG_DIR, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    file_handler = RotatingFileHandler(LOG_PATH, maxBytes=1_048_576, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)
    LOGGER.propagate = False


def get_secret_key():
    secret_key = os.environ.get("FLASK_SECRET_KEY")
    if secret_key:
        return secret_key

    generated_secret = secrets.token_hex(32)
    LOGGER.warning(
        "FLASK_SECRET_KEY is not set. Using an ephemeral secret key for this process. "
        "Set FLASK_SECRET_KEY in the environment for stable production sessions."
    )
    return generated_secret


def create_app():
    configure_logging()
    app = Flask(__name__)
    app.config["SECRET_KEY"] = get_secret_key()
    app.config["PROPAGATE_EXCEPTIONS"] = False
    limiter.init_app(app)

    initialize_prediction_service(app)

    @app.route("/")
    def landing():
        user = session.get("user")
        if app.config.get("MODEL_ERROR"):
            return render_service_unavailable_page(status_code=503)
        return render_page(
            "index.html",
            default_landing_template(),
            title="PCOS Prediction System",
            user=user,
        )

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            form_data = sanitize_registration_form(request.form)
            errors = validate_registration_form(form_data, require_password=True)

            if errors:
                return render_page(
                    "register.html",
                    default_register_template(),
                    title="Register",
                    errors=errors,
                    form_data=form_data,
                )

            user_document = create_user(
                form_data["full_name"],
                form_data["username"],
                form_data["age"],
                form_data["password"],
                form_data["security_question"],
                form_data["security_answer"],
            )
            if user_document is None:
                return render_page(
                    "register.html",
                    default_register_template(),
                    title="Register",
                    errors=["This username is already taken. Please choose a different one."],
                    form_data=form_data,
                )

            session["user"] = build_session_user(user_document)
            session.modified = True
            return redirect(url_for("dashboard"))

        return render_page(
            "register.html",
            default_register_template(),
            title="Register",
            errors=[],
            form_data={},
        )

    @app.route("/login", methods=["GET", "POST"])
    @limiter.limit("5 per minute", methods=["POST"])
    def login():
        if session.get("user"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            form_data = {
                "username": sanitize_text(request.form.get("username", ""), max_length=30),
            }
            password = str(request.form.get("password", "")).strip()

            if not form_data["username"] or not password:
                return render_page(
                    "login.html",
                    default_login_template(),
                    title="Login",
                    errors=["Username and password are required."],
                    form_data=form_data,
                )

            user_document = verify_user(form_data["username"], password)
            if not user_document:
                return render_page(
                    "login.html",
                    default_login_template(),
                    title="Login",
                    errors=["Invalid username or password"],
                    form_data=form_data,
                )

            session["user"] = build_session_user(user_document)
            session.modified = True
            return redirect(url_for("dashboard"))

        return render_page(
            "login.html",
            default_login_template(),
            title="Login",
            errors=[],
            form_data={},
        )

    @app.route("/forgot-password", methods=["GET", "POST"])
    def forgot_password():
        if request.method == "POST":
            username = sanitize_text(request.form.get("username", ""), max_length=30)

            if not username:
                return render_page(
                    "forgot_password.html",
                    default_forgot_password_template(),
                    title="Forgot Password",
                    errors=["Username is required."],
                    form_data={"username": username},
                    username_verified=False,
                    verified_username="",
                    security_question="",
                )

            user_document = get_user_by_username(username)
            if not user_document:
                return render_page(
                    "forgot_password.html",
                    default_forgot_password_template(),
                    title="Forgot Password",
                    errors=["No account found with this username"],
                    form_data={"username": username},
                    username_verified=False,
                    verified_username="",
                    security_question="",
                )

            return render_page(
                "forgot_password.html",
                default_forgot_password_template(),
                title="Forgot Password",
                errors=[],
                form_data={"username": username, "security_answer": ""},
                username_verified=True,
                verified_username=user_document.get("username", ""),
                security_question=user_document.get("security_question", ""),
            )

        return render_page(
            "forgot_password.html",
            default_forgot_password_template(),
            title="Forgot Password",
            errors=[],
            form_data={},
            username_verified=False,
            verified_username="",
            security_question="",
        )

    @app.route("/reset-password", methods=["POST"])
    def reset_password():
        username = sanitize_text(request.form.get("username", ""), max_length=30)
        security_answer = sanitize_text(request.form.get("security_answer", ""), max_length=120)
        new_password = str(request.form.get("new_password", "")).strip()
        confirm_password = str(request.form.get("confirm_password", "")).strip()
        user_document = get_user_by_username(username) if username else None

        if not user_document:
            return render_page(
                "forgot_password.html",
                default_forgot_password_template(),
                title="Forgot Password",
                errors=["No account found with this username"],
                form_data={"username": username},
                username_verified=False,
                verified_username="",
                security_question="",
            )

        if len(new_password) < 6:
            return render_page(
                "forgot_password.html",
                default_forgot_password_template(),
                title="Forgot Password",
                errors=["Password must be at least 6 characters."],
                form_data={"username": username, "security_answer": security_answer},
                username_verified=True,
                verified_username=user_document.get("username", ""),
                security_question=user_document.get("security_question", ""),
            )

        if new_password != confirm_password:
            return render_page(
                "forgot_password.html",
                default_forgot_password_template(),
                title="Forgot Password",
                errors=["Passwords do not match"],
                form_data={"username": username, "security_answer": security_answer},
                username_verified=True,
                verified_username=user_document.get("username", ""),
                security_question=user_document.get("security_question", ""),
            )

        if not verify_security_answer(username, security_answer):
            return render_page(
                "forgot_password.html",
                default_forgot_password_template(),
                title="Forgot Password",
                errors=["Security answer is incorrect"],
                form_data={"username": username, "security_answer": ""},
                username_verified=True,
                verified_username=user_document.get("username", ""),
                security_question=user_document.get("security_question", ""),
            )

        update_password_by_username(username, new_password)
        flash("Password reset successfully. Please login.")
        return redirect(url_for("login"))

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("landing"))

    @app.route("/delete-account", methods=["POST"])
    def delete_account():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))

        delete_user_account(user.get("id"))
        session.clear()
        flash("Your account has been deleted.")
        return redirect(url_for("landing"))

    @app.route("/admin/login", methods=["GET", "POST"])
    @limiter.limit("3 per minute", methods=["POST"])
    def admin_login():
        if session.get("admin", {}).get("role") == "admin":
            return redirect(url_for("admin_dashboard"))

        errors = []
        form_data = {"email": sanitize_text(request.form.get("email", ""), max_length=254)} if request.method == "POST" else {}

        if request.method == "POST":
            password = str(request.form.get("password", "")).strip()
            if form_data["email"] == ADMIN_EMAIL and password == ADMIN_PASSWORD:
                session["admin"] = {"role": "admin"}
                session.modified = True
                return redirect(url_for("admin_dashboard"))
            errors.append("Invalid admin email or password.")

        return render_page(
            "admin_login.html",
            default_admin_login_template(),
            title="Admin Portal - PCOS Detection System",
            errors=errors,
            form_data=form_data,
        )

    @app.route("/admin/dashboard")
    def admin_dashboard():
        admin_session = session.get("admin", {})
        if admin_session.get("role") != "admin":
            return redirect(url_for("admin_login"))

        all_users = [serialize_user_record(user_record) for user_record in get_all_users()]
        all_predictions = [serialize_prediction_record(record) for record in get_all_predictions()]
        stats = get_system_stats()
        user_lookup = {user_record["id"]: user_record for user_record in all_users}
        prediction_counts = {}

        for record in all_predictions:
            user_id = record.get("user_id")
            prediction_counts[user_id] = prediction_counts.get(user_id, 0) + 1

        for user_record in all_users:
            user_record["prediction_count"] = prediction_counts.get(user_record["id"], 0)

        enriched_predictions = []
        for record in all_predictions:
            patient = user_lookup.get(record.get("user_id"), {})
            risk_details = get_risk_details(record.get("risk_score"))
            enriched_predictions.append(
                {
                    **record,
                    "patient_name": patient.get("full_name", "Unknown User"),
                    "patient_username": patient.get("username", ""),
                    "risk_level": risk_details["risk_level"],
                    "risk_percentage": risk_details["risk_percentage"],
                    "result_key": "positive" if record.get("prediction") == 1 else "negative",
                }
            )

        stats["avg_risk_percentage"] = round(stats["avg_risk_score"] * 100, 2) if stats["avg_risk_score"] is not None else None

        return render_page(
            "admin_dashboard.html",
            default_admin_dashboard_template(),
            title="Admin Dashboard",
            admin_email=ADMIN_EMAIL,
            stats=stats,
            users=all_users,
            predictions=enriched_predictions,
        )

    @app.route("/admin/logout")
    def admin_logout():
        session.pop("admin", None)
        session.modified = True
        return redirect(url_for("admin_login"))

    @app.route("/dashboard")
    def dashboard():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))
        if app.config.get("MODEL_ERROR"):
            return render_service_unavailable_page(status_code=503)

        history = serialize_prediction_history(get_user_predictions(user.get("id")))
        latest_prediction = history[0] if history else None
        positive_count = sum(1 for h in history if h.get("prediction") == 1)
        negative_count = sum(1 for h in history if h.get("prediction") == 0)
        trend_labels = [item["timestamp"][:10] for item in history]
        trend_scores = [item["risk_score"] * 100 if item["risk_score"] else 0 for item in history]
        trend_labels.reverse()
        trend_scores.reverse()

        return render_page(
            "dashboard.html",
            default_dashboard_template(),
            title="Dashboard",
            user=user,
            history=history,
            latest_prediction=latest_prediction,
            positive_count=positive_count,
            negative_count=negative_count,
            trend_labels=trend_labels,
            trend_scores=trend_scores,
        )

    @app.route("/profile", methods=["GET", "POST"])
    def profile():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))

        errors = []
        form_data = {
            "full_name": user.get("full_name", ""),
            "age": user.get("age", ""),
            "username": user.get("username", ""),
        }

        if request.method == "POST":
            form_data = {
                "full_name": sanitize_text(request.form.get("full_name", ""), max_length=80),
                "age": sanitize_text(request.form.get("age", ""), max_length=3),
                "username": sanitize_text(request.form.get("username", ""), max_length=30),
            }
            errors = validate_profile_form(form_data)

            if not errors:
                updated = update_user_profile(
                    user.get("id"),
                    form_data["full_name"],
                    form_data["age"],
                    form_data["username"],
                )
                if not updated:
                    errors.append("This username is already taken. Please choose a different one.")
                else:
                    session["user"] = {
                        **user,
                        "full_name": form_data["full_name"],
                        "age": form_data["age"],
                        "username": form_data["username"].strip().lower(),
                    }
                    session.modified = True
                    flash("Profile updated successfully")
                    return redirect(url_for("profile"))

        return render_page(
            "profile.html",
            default_profile_template(),
            title="My Profile",
            user=session.get("user"),
            errors=errors,
            form_data=form_data,
        )

    @app.route("/compare")
    def compare():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))

        prediction_id_one = str(request.args.get("id1", "")).strip()
        prediction_id_two = str(request.args.get("id2", "")).strip()

        if not prediction_id_one or not prediction_id_two or prediction_id_one == prediction_id_two:
            flash("Please select two different predictions to compare.")
            return redirect(url_for("dashboard"))

        try:
            object_id_one = ObjectId(prediction_id_one)
            object_id_two = ObjectId(prediction_id_two)
        except Exception:
            flash("Selected predictions could not be found.")
            return redirect(url_for("dashboard"))

        user_history = {item["id"]: item for item in serialize_prediction_history(get_user_predictions(user.get("id")))}
        prediction_one = user_history.get(prediction_id_one)
        prediction_two = user_history.get(prediction_id_two)

        if not prediction_one or not prediction_two:
            flash("Selected predictions could not be found.")
            return redirect(url_for("dashboard"))

        serialized_one = prediction_one
        serialized_two = prediction_two
        comparison_fields = build_comparison_fields(app.config["FEATURE_SPECS"])
        comparison_rows = build_comparison_rows(serialized_one, serialized_two, comparison_fields)

        return render_page(
            "compare.html",
            default_compare_template(),
            title="Compare Predictions",
            user=user,
            prediction_one=build_comparison_prediction(serialized_one),
            prediction_two=build_comparison_prediction(serialized_two),
            comparison_rows=comparison_rows,
            comparison_summary=build_comparison_summary(serialized_one, serialized_two, comparison_rows),
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))
        if app.config.get("MODEL_ERROR"):
            return render_service_unavailable_page(status_code=503)

        if request.method == "POST":
            try:
                has_ultrasound = request.form.get("has_ultrasound", "0") == "1"
                input_frame, cleaned_inputs = build_feature_frame(
                    request.form,
                    app.config["FEATURE_COLUMNS"],
                    app.config["FEATURE_SPECS"],
                    app.config["ULTRASOUND_MEDIANS"],
                    has_ultrasound=has_ultrasound,
                )
                result = predict_pcos(app.config["MODEL"], input_frame)
                history_record = serialize_prediction_record(
                    save_prediction(
                        user.get("id"),
                        cleaned_inputs,
                        result["prediction"],
                        result["label"],
                        result["risk_score"],
                        has_ultrasound,
                    )
                )
                recommendations = generate_recommendations(
                    result["prediction"],
                    cleaned_inputs,
                )
                shap_values = compute_shap_values(
                    app.config["MODEL"],
                    app.config["SHAP_EXPLAINER"],
                    input_frame,
                    app.config["FEATURE_NAMES_OUT"],
                )
                session["last_recommendations"] = recommendations
                session["last_prediction"] = {
                    "label": result["label"],
                    "risk_score": result["risk_score"],
                    "risk_level": result["risk_level"],
                    "risk_color": result["risk_color"],
                    "prediction": result["prediction"],
                }
                session["last_inputs"] = cleaned_inputs
                session["shap_values"] = shap_values
                session.modified = True
                log_prediction(user, history_record)
            except ValueError as exc:
                return render_prediction_page(
                    user=user,
                    errors=[str(exc)],
                    form_data=request.form,
                    prediction=None,
                )
            except Exception:  # pragma: no cover
                LOGGER.exception("Prediction failure for user_id=%s", user.get("id"))
                return render_prediction_page(
                    user=user,
                    errors=["Prediction could not be completed right now. Please review the inputs and try again."],
                    form_data=request.form,
                    prediction=None,
                )

            return redirect(url_for("recommendations"))

        return render_prediction_page(
            user=user,
            errors=[],
            form_data={},
            prediction=None,
        )

    @app.route("/recommendations")
    def recommendations():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))

        last_prediction = session.get("last_prediction")
        if not last_prediction:
            return redirect(url_for("predict"))

        return render_page(
            "recommendations.html",
            default_error_template(),
            title="Your Recommendations",
            user=user,
            prediction=last_prediction,
            risk_level=last_prediction.get("risk_level"),
            recommendations=session.get("last_recommendations", {}),
            shap_values=session.get("shap_values", []),
        )

    @app.route("/download-report")
    def download_report():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))

        last_prediction = session.get("last_prediction")
        last_recommendations = session.get("last_recommendations")
        last_inputs = session.get("last_inputs")

        if not last_prediction:
            return redirect(url_for("dashboard"))

        from flask import Response
        from report import generate_pdf_report

        pdf_bytes = generate_pdf_report(
            user,
            last_prediction,
            last_inputs,
            last_recommendations,
        )

        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=PCOS_Report.pdf"},
        )

    @app.route("/api/history")
    def api_history():
        user = session.get("user")
        if not user:
            return redirect(url_for("login"))
        return jsonify(serialize_prediction_history(get_user_predictions(user.get("id"))))

    @app.errorhandler(500)
    def handle_internal_error(_error):
        LOGGER.exception("Unhandled internal server error")
        return render_error_page(
            title="System Error",
            heading="Something went wrong",
            message="The application could not complete the request safely.",
            status_code=500,
        )

    @app.errorhandler(429)
    def rate_limit_exceeded(_error):
        return render_page(
            "login.html",
            default_login_template(),
            title="Login",
            errors=["Too many login attempts. Please wait 1 minute before trying again."],
            form_data={}
        ), 429

    return app


def initialize_prediction_service(app):
    try:
        model, feature_columns = load_artifacts()
        shap_explainer, feature_names_out = load_shap_explainer()
        feature_specs = build_feature_specs(feature_columns)
        validate_feature_contract(feature_columns, feature_specs)
        app.config["MODEL"] = model
        app.config["SHAP_EXPLAINER"] = shap_explainer
        app.config["FEATURE_COLUMNS"] = feature_columns
        app.config["FEATURE_NAMES_OUT"] = feature_names_out
        app.config["FEATURE_SPECS"] = feature_specs
        app.config["ULTRASOUND_MEDIANS"] = load_ultrasound_medians()
        app.config["MODEL_ERROR"] = None
    except Exception:
        LOGGER.exception("Failed to initialize prediction service")
        app.config["MODEL"] = None
        app.config["SHAP_EXPLAINER"] = None
        app.config["FEATURE_COLUMNS"] = []
        app.config["FEATURE_NAMES_OUT"] = []
        app.config["FEATURE_SPECS"] = []
        app.config["ULTRASOUND_MEDIANS"] = {}
        app.config["MODEL_ERROR"] = "Prediction service is unavailable because the trained model could not be loaded."


def sanitize_registration_form(form_data):
    return {
        "full_name": sanitize_text(form_data.get("full_name", ""), max_length=80),
        "username": sanitize_text(form_data.get("username", ""), max_length=30),
        "age": sanitize_text(form_data.get("age", ""), max_length=3),
        "password": str(form_data.get("password", "")).strip(),
        "confirm_password": str(form_data.get("confirm_password", "")).strip(),
        "security_question": sanitize_text(form_data.get("security_question", ""), max_length=120),
        "security_answer": sanitize_text(form_data.get("security_answer", ""), max_length=120),
    }


def validate_registration_form(form_data, require_password=False):
    errors = []
    if not form_data["full_name"] or len(form_data["full_name"]) < 2:
        errors.append("Full name is required.")
    if not form_data["username"]:
        errors.append("Username is required.")
    elif not USERNAME_REGEX.fullmatch(form_data["username"]):
        errors.append("Username must be 3-30 characters and contain only letters, numbers, and underscores.")
    if not form_data["age"]:
        errors.append("Age is required.")
    if require_password:
        if not form_data["password"] or not form_data["confirm_password"]:
            errors.append("Password and confirm password are required.")
        elif len(form_data["password"]) < 6:
            errors.append("Password must be at least 6 characters.")
        elif form_data["password"] != form_data["confirm_password"]:
            errors.append("Password and confirm password must match.")
    if not form_data["security_question"]:
        errors.append("Security question is required.")
    if not form_data["security_answer"]:
        errors.append("Security answer is required.")

    age_value = form_data["age"]
    if age_value:
        try:
            age_number = int(age_value)
            if age_number < 10 or age_number > 65:
                errors.append("Age must be between 10 and 65.")
        except ValueError:
            errors.append("Age must be a whole number.")

    return errors


def validate_profile_form(form_data):
    errors = []
    if not form_data["full_name"] or len(form_data["full_name"]) < 2:
        errors.append("Full name is required.")
    if not form_data["username"]:
        errors.append("Username is required.")
    elif not USERNAME_REGEX.fullmatch(form_data["username"]):
        errors.append("Username must be 3-30 characters and contain only letters, numbers, and underscores.")
    if not form_data["age"]:
        errors.append("Age is required.")
    else:
        try:
            age_number = int(form_data["age"])
            if age_number < 10 or age_number > 65:
                errors.append("Age must be between 10 and 65.")
        except ValueError:
            errors.append("Age must be a whole number.")
    return errors


def build_session_user(user_document):
    return {
        "id": str(user_document.get("_id")),
        "full_name": user_document.get("full_name", ""),
        "age": str(user_document.get("age", "")),
        "username": user_document.get("username", ""),
        "registered_at": serialize_datetime(user_document.get("created_at")),
    }


def serialize_user_record(record):
    serialized = dict(record)
    if "_id" in serialized:
        serialized["id"] = str(serialized.pop("_id"))
    serialized["created_at"] = serialize_datetime(serialized.get("created_at"))
    return serialized


def render_prediction_page(user, errors, form_data, prediction):
    return render_page(
        "predict.html",
        default_predict_template(),
        title="Predict",
        user=user,
        field_specs=app.config["FEATURE_SPECS"],
        errors=errors,
        form_data=form_data,
        prediction=prediction,
    )


def render_service_unavailable_page(status_code=503):
    return render_error_page(
        title="Service Unavailable",
        heading="Prediction service unavailable",
        message="The trained model is missing or could not be loaded. Please restore the model artifacts and try again.",
        status_code=status_code,
    )


def render_error_page(title, heading, message, status_code):
    html = render_page(
        "error.html",
        default_error_template(),
        title=title,
        heading=heading,
        message=message,
    )
    return html, status_code


def log_prediction(user, record):
    LOGGER.info(
        "prediction_saved user_id=%s outcome=%s risk_score=%s timestamp=%s",
        user.get("id"),
        record.get("label"),
        record.get("risk_score"),
        record.get("timestamp"),
    )


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def serialize_datetime(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def serialize_prediction_record(record):
    serialized = dict(record)
    if "_id" in serialized:
        serialized["id"] = str(serialized.pop("_id"))
    serialized["timestamp"] = serialize_datetime(serialized.get("timestamp"))
    return serialized


def serialize_prediction_history(records):
    return [serialize_prediction_record(record) for record in records]


def get_risk_details(risk_score):
    if risk_score is None:
        return {
            "risk_level": "Unavailable",
            "risk_color": "#64748b",
            "risk_percentage": None,
        }

    risk_percentage = round(risk_score * 100, 2)
    if risk_score < 0.30:
        risk_level = "Low Risk"
        risk_color = "#16a34a"
    elif risk_score < 0.60:
        risk_level = "Moderate Risk"
        risk_color = "#f59e0b"
    else:
        risk_level = "High Risk"
        risk_color = "#dc2626"

    return {
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_percentage": risk_percentage,
    }


def build_comparison_prediction(record):
    prediction = dict(record)
    prediction.update(get_risk_details(prediction.get("risk_score")))
    prediction["result_key"] = "positive" if prediction.get("prediction") == 1 else "negative"
    prediction["result_color"] = "#dc2626" if prediction["result_key"] == "positive" else "#16a34a"
    return prediction


def build_comparison_fields(feature_specs):
    fields = []
    for spec in feature_specs:
        fields.append(
            {
                "label": spec.get("name", ""),
                "input_key": spec.get("name", ""),
                "fallback_key": spec.get("label", ""),
                "type": spec.get("type", "number"),
                "options": spec.get("options", []),
            }
        )
    return fields


def format_comparison_value(raw_value, field):
    if raw_value in (None, ""):
        return "--"

    options = {str(option.get("value")): option.get("label", "") for option in field.get("options", [])}
    return options.get(str(raw_value), str(raw_value))


def parse_numeric_difference(first_value, second_value, field):
    if field.get("type") != "number":
        return None

    try:
        numeric_first = float(first_value)
        numeric_second = float(second_value)
    except (TypeError, ValueError):
        return None

    baseline = abs(numeric_first)
    if baseline == 0:
        return 100.0 if numeric_second != 0 else 0.0
    return abs(numeric_second - numeric_first) / baseline * 100


def build_comparison_rows(prediction_one, prediction_two, comparison_fields):
    rows = []
    inputs_one = prediction_one.get("inputs", {})
    inputs_two = prediction_two.get("inputs", {})

    for field in comparison_fields:
        raw_value_one = inputs_one.get(field["input_key"], inputs_one.get(field["fallback_key"]))
        raw_value_two = inputs_two.get(field["input_key"], inputs_two.get(field["fallback_key"]))
        difference_percent = parse_numeric_difference(raw_value_one, raw_value_two, field)
        is_significant = difference_percent is not None and difference_percent > 10

        rows.append(
            {
                "label": field["label"],
                "value_one": format_comparison_value(raw_value_one, field),
                "value_two": format_comparison_value(raw_value_two, field),
                "is_different": str(raw_value_one) != str(raw_value_two),
                "is_significant": is_significant,
                "difference_percent": round(difference_percent, 2) if difference_percent is not None else None,
            }
        )

    return rows


def build_comparison_summary(prediction_one, prediction_two, comparison_rows):
    changed_fields = [row for row in comparison_rows if row["is_different"]]
    significant_changes = [row for row in comparison_rows if row["is_significant"]]
    summary_points = []

    if prediction_one.get("label") != prediction_two.get("label"):
        summary_points.append(
            f"Outcome changed from {prediction_one.get('label')} to {prediction_two.get('label')}."
        )
    else:
        summary_points.append(f"Outcome stayed the same: {prediction_one.get('label')}.")

    first_risk = get_risk_details(prediction_one.get("risk_score"))
    second_risk = get_risk_details(prediction_two.get("risk_score"))
    if first_risk["risk_percentage"] is not None and second_risk["risk_percentage"] is not None:
        delta = round(second_risk["risk_percentage"] - first_risk["risk_percentage"], 2)
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "stayed the same"
        if delta == 0:
            summary_points.append(
                f"Risk score stayed the same at {first_risk['risk_percentage']:.2f}%."
            )
        else:
            summary_points.append(
                f"Risk score {direction} by {abs(delta):.2f}% ({first_risk['risk_percentage']:.2f}% to {second_risk['risk_percentage']:.2f}%)."
            )
    else:
        summary_points.append("Risk score is unavailable for at least one prediction.")

    if significant_changes:
        top_changes = ", ".join(row["label"] for row in significant_changes[:4])
        summary_points.append(
            f"{len(significant_changes)} input values changed significantly: {top_changes}."
        )
    elif changed_fields:
        summary_points.append(f"{len(changed_fields)} input values changed, but none exceeded the 10% threshold.")
    else:
        summary_points.append("No input value changes were detected.")

    return summary_points


def render_page(template_name, fallback_template, **context):
    try:
        template_path = os.path.join(BASE_DIR, "templates", template_name)
        if os.path.exists(template_path) and os.path.getsize(template_path) == 0:
            return render_template_string(fallback_template, **context)
        return render_template(template_name, **context)
    except TemplateNotFound:
        return render_template_string(fallback_template, **context)


def default_landing_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      {% with messages = get_flashed_messages() %}
        {% for message in messages %}
          <p style="color:green;font-weight:700;">{{ message }}</p>
        {% endfor %}
      {% endwith %}
      <h1>PCOS Prediction System</h1>
      <p>Predict PCOS risk using patient clinical and lifestyle data.</p>
      {% if user %}
        <p>Welcome, {{ user.full_name }}.</p>
        <p><a href="{{ url_for('dashboard') }}">Go to dashboard</a></p>
        <p><a href="{{ url_for('predict') }}">Start prediction</a></p>
      {% else %}
        <p><a href="{{ url_for('register') }}">Register user</a></p>
      {% endif %}
      <p style="font-size:11px;color:#64748b;"><a href="{{ url_for('admin_login') }}" style="color:#64748b;text-decoration:none;">Admin Login</a></p>
    </body>
    </html>
    """


def default_register_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      <h1>User Registration</h1>
      {% for error in errors %}
        <p style="color:red;">{{ error }}</p>
      {% endfor %}
      <form method="post">
        <label>Full Name</label><br>
        <input type="text" name="full_name" value="{{ form_data.get('full_name', '') }}"><br><br>
        <label>Username</label><br>
        <input type="text" name="username" value="{{ form_data.get('username', '') }}"><br><br>
        <label>Age</label><br>
        <input type="number" name="age" value="{{ form_data.get('age', '') }}"><br><br>
        <label>Password</label><br>
        <input type="password" name="password"><br><br>
        <label>Confirm Password</label><br>
        <input type="password" name="confirm_password"><br><br>
        <label>Security Question</label><br>
        <input type="text" name="security_question" value="{{ form_data.get('security_question', '') }}"><br><br>
        <label>Security Answer</label><br>
        <input type="text" name="security_answer" value="{{ form_data.get('security_answer', '') }}"><br><br>
        <button type="submit">Continue</button>
      </form>
      <p><a href="{{ url_for('landing') }}">Back</a></p>
    </body>
    </html>
    """


def default_login_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      <h1>Login</h1>
      {% for error in errors %}
        <p style="color:red;">{{ error }}</p>
      {% endfor %}
      <form method="post">
        <label>Username</label><br>
        <input type="text" name="username" value="{{ form_data.get('username', '') }}"><br><br>
        <label>Password</label><br>
        <input type="password" name="password"><br><br>
        <button type="submit">Login</button>
      </form>
      <p><a href="{{ url_for('register') }}">Register</a></p>
    </body>
    </html>
    """


def default_dashboard_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      <h1>Dashboard</h1>
      <p>User: {{ user.full_name }}</p>
      <p>Username: {{ user.username }}</p>
      <p><a href="{{ url_for('predict') }}">New prediction</a></p>
      {% if latest_prediction %}
        <h2>Latest Result</h2>
        <p>{{ latest_prediction.label }}</p>
        <p>Risk score: {{ latest_prediction.risk_score }}</p>
        <p>Time: {{ latest_prediction.timestamp }}</p>
      {% endif %}
      <h2>History</h2>
      {% if history %}
        <ul>
        {% for item in history %}
          <li>{{ item.timestamp }} - {{ item.label }} {% if item.risk_score is not none %}(risk {{ item.risk_score }}){% endif %}</li>
        {% endfor %}
        </ul>
      {% else %}
        <p>No predictions yet.</p>
      {% endif %}
    </body>
    </html>
    """


def default_forgot_password_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      <h1>Forgot Password</h1>
      {% for error in errors %}
        <p style="color:red;">{{ error }}</p>
      {% endfor %}
      {% if username_verified %}
        <form method="post" action="{{ url_for('reset_password') }}">
          <input type="hidden" name="username" value="{{ verified_username }}">
          <label>Security Question</label><br>
          <input type="text" value="{{ security_question }}" readonly><br><br>
          <label>Security Answer</label><br>
          <input type="text" name="security_answer"><br><br>
          <label>New Password</label><br>
          <input type="password" name="new_password"><br><br>
          <label>Confirm Password</label><br>
          <input type="password" name="confirm_password"><br><br>
          <button type="submit">Reset Password</button>
        </form>
      {% else %}
        <form method="post" action="{{ url_for('forgot_password') }}">
          <label>Username</label><br>
          <input type="text" name="username" value="{{ form_data.get('username', '') }}"><br><br>
          <button type="submit">Find My Account</button>
        </form>
      {% endif %}
    </body>
    </html>
    """


def default_profile_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{{ title }}</title>
    </head>
    <body>
      <main style="max-width:720px;margin:40px auto;padding:24px;font-family:sans-serif;">
        <h1>My Profile</h1>
        {% with messages = get_flashed_messages() %}
          {% for message in messages %}
            <p style="color:green;">{{ message }}</p>
          {% endfor %}
        {% endwith %}
        {% for error in errors %}
          <p style="color:red;">{{ error }}</p>
        {% endfor %}
        <form method="post">
          <label>Full Name</label><br>
          <input type="text" name="full_name" value="{{ form_data.get('full_name', '') }}"><br><br>
          <label>Age</label><br>
          <input type="number" name="age" value="{{ form_data.get('age', '') }}"><br><br>
          <label>Email</label><br>
          <input type="email" name="email" value="{{ form_data.get('email', '') }}"><br><br>
          <button type="submit">Save Changes</button>
        </form>
        <p><a href="{{ url_for('dashboard') }}">Back to Dashboard</a></p>
      </main>
    </body>
    </html>
    """


def default_predict_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <title>{{ title }}</title>
    </head>
    <body>
      <h1>PCOS Prediction Form</h1>
      <p><a href="{{ url_for('dashboard') }}">Back to dashboard</a></p>
      {% for error in errors %}
        <p style="color:red;">{{ error }}</p>
      {% endfor %}
      {% if prediction %}
        <h2>Prediction Result</h2>
        <p>{{ prediction.label }}</p>
        <p>Risk score: {{ prediction.risk_score }}</p>
      {% endif %}
      <form method="post">
        {% for field in field_specs %}
          <label>{{ field.label }}</label><br>
          {% if field.type == 'select' %}
            <select name="{{ field.name }}">
              <option value="">Select</option>
              {% for option in field.options %}
                <option value="{{ option.value }}" {% if form_data.get(field.name) == option.value %}selected{% endif %}>{{ option.label }}</option>
              {% endfor %}
            </select>
          {% else %}
            <input type="number" step="{{ field.step }}" name="{{ field.name }}" value="{{ form_data.get(field.name, '') }}">
          {% endif %}
          <br><br>
        {% endfor %}
        <button type="submit">Predict</button>
      </form>
    </body>
    </html>
    """


def default_error_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{{ title }}</title>
    </head>
    <body>
      <main style="max-width:720px;margin:80px auto;padding:24px;font-family:sans-serif;">
        <h1>{{ heading }}</h1>
        <p>{{ message }}</p>
      </main>
    </body>
    </html>
    """


def default_admin_login_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{{ title }}</title>
    </head>
    <body>
      <main style="max-width:420px;margin:80px auto;padding:24px;font-family:sans-serif;">
        <h1>Admin Portal</h1>
        {% for error in errors %}
          <p style="color:red;">{{ error }}</p>
        {% endfor %}
        <form method="post">
          <label>Email</label><br>
          <input type="email" name="email" value="{{ form_data.get('email', '') }}"><br><br>
          <label>Password</label><br>
          <input type="password" name="password"><br><br>
          <button type="submit">Login</button>
        </form>
      </main>
    </body>
    </html>
    """


def default_admin_dashboard_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{{ title }}</title>
    </head>
    <body>
      <main style="max-width:1100px;margin:40px auto;padding:24px;font-family:sans-serif;">
        <h1>Admin Dashboard</h1>
        <p>Total users: {{ stats.total_users }}</p>
        <p>Total predictions: {{ stats.total_predictions }}</p>
      </main>
    </body>
    </html>
    """


def default_compare_template():
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{{ title }}</title>
    </head>
    <body>
      <main style="max-width:960px;margin:40px auto;padding:24px;font-family:sans-serif;">
        <h1>Compare Predictions</h1>
        <p><a href="{{ url_for('dashboard') }}">Back to dashboard</a></p>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:24px;">
          <section>
            <h2>Prediction 1</h2>
            <p>{{ prediction_one.timestamp }}</p>
            <p>{{ prediction_one.label }}</p>
          </section>
          <section>
            <h2>Prediction 2</h2>
            <p>{{ prediction_two.timestamp }}</p>
            <p>{{ prediction_two.label }}</p>
          </section>
        </div>
      </main>
    </body>
    </html>
    """


app = create_app()
