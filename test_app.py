from __future__ import annotations

import traceback
from typing import Callable
from uuid import uuid4

from app import app
from predict import load_artifacts


class TestReport:
    def __init__(self):
        self.results = []

    def add(self, name: str, passed: bool, details: str = ""):
        self.results.append(
            {
                "name": name,
                "passed": passed,
                "details": details,
            }
        )

    def print_report(self):
        print("PCOS Flask QA Report")
        print("=" * 60)

        passed_count = 0
        failed_count = 0

        for result in self.results:
            status = "PASS" if result["passed"] else "FAIL"
            print(f"[{status}] {result['name']}")
            if result["details"]:
                print(f"  {result['details']}")
            if result["passed"]:
                passed_count += 1
            else:
                failed_count += 1

        print("-" * 60)
        print(f"Summary: {passed_count} passed, {failed_count} failed, {len(self.results)} total")


def run_test(report: TestReport, name: str, test_func: Callable[[], None]):
    try:
        test_func()
        report.add(name, True)
    except Exception as exc:
        details = f"{exc}\n{traceback.format_exc(limit=2)}".strip()
        report.add(name, False, details)


def make_authenticated_client():
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = {
            "id": "qa-user-1",
            "full_name": "QA User",
            "age": "28",
            "username": "testuser123",
            "registered_at": "2026-04-28T00:00:00+00:00",
        }
    return client


def build_valid_prediction_payload():
    return {
        "has_ultrasound": "1",
        "Age (yrs)": "28",
        "Weight (Kg)": "58",
        "Height(Cm)": "160",
        "BMI": "22.6",
        "Cycle(R/I)": "2",
        "Cycle length(days)": "5",
        "Weight gain(Y/N)": "0",
        "hair growth(Y/N)": "0",
        "Skin darkening (Y/N)": "0",
        "Hair loss(Y/N)": "0",
        "Pimples(Y/N)": "0",
        "Fast food (Y/N)": "0",
        "Reg.Exercise(Y/N)": "1",
        "FSH(mIU/mL)": "6.2",
        "LH(mIU/mL)": "2.1",
        "FSH/LH": "2.95",
        "AMH(ng/mL)": "2.5",
        "TSH (mIU/L)": "2.1",
        "PRL(ng/mL)": "18.2",
        "Follicle No. (L)": "4",
        "Follicle No. (R)": "4",
        "Avg. F size (L) (mm)": "16",
        "Avg. F size (R) (mm)": "16",
        "Endometrium (mm)": "7.2",
    }


def test_model_loading():
    model, features = load_artifacts()
    assert model is not None, "Model object is None."
    assert isinstance(features, list) and features, "Feature list is missing or empty."


def test_feature_file_loading():
    _, features = load_artifacts()
    expected = app.config.get("FEATURE_COLUMNS", [])
    assert expected, "Flask app has no configured feature columns."
    assert features == expected, "Loaded features do not match Flask configured feature columns."


def test_register_and_dashboard_routes():
    client = app.test_client()
    unique_username = f"route_{uuid4().hex[:8]}"

    register_get = client.get("/register")
    assert register_get.status_code == 200, f"/register GET returned {register_get.status_code}"

    register_post = client.post(
        "/register",
        data={
            "full_name": "Route Test User",
            "username": unique_username,
            "age": "29",
            "password": "secret123",
            "confirm_password": "secret123",
            "security_question": "What is your mother's maiden name?",
            "security_answer": "testanswer",
        },
        follow_redirects=False,
    )
    assert register_post.status_code == 302, f"/register POST returned {register_post.status_code}"
    assert register_post.headers.get("Location", "").endswith("/dashboard"), "Register did not redirect to /dashboard"

    with client.session_transaction() as session:
        session["user"] = {
            "id": "route-user-1",
            "full_name": "Route Test User",
            "age": "29",
            "username": "testuser123",
            "registered_at": "2026-04-28T00:00:00+00:00",
        }

    dashboard_get = client.get("/dashboard")
    assert dashboard_get.status_code == 200, f"/dashboard GET returned {dashboard_get.status_code}"


def test_prediction_endpoint_post():
    client = make_authenticated_client()
    response = client.post("/predict", data=build_valid_prediction_payload(), follow_redirects=False)

    assert response.status_code == 302, f"/predict POST returned {response.status_code}"
    assert response.headers.get("Location", "").endswith("/recommendations"), "Predict did not redirect to /recommendations"

    with client.session_transaction() as session:
        assert session.get("last_prediction"), "Prediction was not stored in session."
        assert session.get("last_recommendations"), "Recommendations were not stored in session."
        assert session.get("last_inputs"), "Prediction inputs were not stored in session."


def test_invalid_input_handling():
    client = make_authenticated_client()
    invalid_payload = build_valid_prediction_payload()
    invalid_payload["Age (yrs)"] = "abc"

    response = client.post("/predict", data=invalid_payload)
    body = response.get_data(as_text=True)

    assert response.status_code == 200, f"Invalid /predict POST returned {response.status_code}"
    assert (
        "Invalid numeric value for" in body
        or "Invalid categorical value for" in body
        or "Prediction could not be completed" in body
    ), "Invalid input did not produce a user-facing validation message."


def main():
    report = TestReport()

    run_test(report, "Model loading success", test_model_loading)
    run_test(report, "Feature file loading", test_feature_file_loading)
    run_test(report, "Register and dashboard routes", test_register_and_dashboard_routes)
    run_test(report, "Prediction endpoint /predict POST", test_prediction_endpoint_post)
    run_test(report, "Invalid input handling", test_invalid_input_handling)

    report.print_report()


if __name__ == "__main__":
    main()
