import os
from datetime import datetime, timezone

from bson import ObjectId
from pymongo import MongoClient
from werkzeug.security import check_password_hash, generate_password_hash


MONGO_URI = os.environ.get(
    "MONGO_URI",
    "mongodb://localhost:27017/"
)
client = MongoClient(MONGO_URI)
db = client["pcos_db"]
DATABASE_NAME = "pcos_db"
USERS_COLLECTION = "users"
PREDICTIONS_COLLECTION = "predictions"


users = db[USERS_COLLECTION]
predictions = db[PREDICTIONS_COLLECTION]


def utc_now():
    return datetime.now(timezone.utc)


def normalize_username(username):
    return str(username).strip().lower()


def create_user(full_name, username, age, password, security_question, security_answer):
    normalized_username = normalize_username(username)
    existing_user = users.find_one({"username": normalized_username})
    if existing_user:
        return None

    user_document = {
        "full_name": full_name,
        "username": normalized_username,
        "age": age,
        "password": generate_password_hash(password),
        "security_question": security_question,
        "security_answer": generate_password_hash(security_answer),
        "created_at": utc_now(),
    }

    insert_result = users.insert_one(user_document)
    return users.find_one({"_id": insert_result.inserted_id})


def get_user_by_username(username):
    return users.find_one({"username": normalize_username(username)})


def verify_user(username, password):
    user_document = get_user_by_username(username)
    if not user_document:
        return None

    if not check_password_hash(user_document["password"], password):
        return None

    return user_document


def verify_security_answer(username, answer):
    user_document = get_user_by_username(username)
    if not user_document:
        return False

    return check_password_hash(user_document["security_answer"], answer)


def update_password_by_username(username, new_password):
    user_document = get_user_by_username(username)
    if not user_document:
        return False

    update_result = users.update_one(
        {"_id": user_document["_id"]},
        {"$set": {"password": generate_password_hash(new_password)}},
    )
    return update_result.matched_count > 0


def save_prediction(user_id, inputs, prediction, label, risk_score, has_ultrasound):
    prediction_record = {
        "user_id": user_id,
        "inputs": inputs,
        "prediction": prediction,
        "label": label,
        "risk_score": risk_score,
        "has_ultrasound": has_ultrasound,
        "timestamp": utc_now(),
    }

    insert_result = predictions.insert_one(prediction_record)
    return predictions.find_one({"_id": insert_result.inserted_id})


def get_user_predictions(user_id):
    return list(predictions.find({"user_id": user_id}).sort("timestamp", -1))


def get_all_users():
    return list(users.find({}, {"password": 0, "security_answer": 0, "hashed_password": 0}).sort("created_at", -1))


def get_all_predictions():
    return list(predictions.find({}).sort("timestamp", -1))


def get_system_stats():
    total_users = users.count_documents({})
    total_predictions = predictions.count_documents({})
    positive_count = predictions.count_documents({"prediction": 1})
    negative_count = predictions.count_documents({"prediction": 0})

    aggregation = list(
        predictions.aggregate(
            [
                {"$match": {"risk_score": {"$ne": None}}},
                {"$group": {"_id": None, "avg_risk_score": {"$avg": "$risk_score"}}},
            ]
        )
    )
    avg_risk_score = aggregation[0]["avg_risk_score"] if aggregation else None

    return {
        "total_users": total_users,
        "total_predictions": total_predictions,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "avg_risk_score": avg_risk_score,
    }


def update_user_profile(user_id, full_name, age, username):
    user_object_id = ObjectId(user_id)
    normalized_username = normalize_username(username)
    existing_user = users.find_one({"username": normalized_username, "_id": {"$ne": user_object_id}}, {"_id": 1})
    if existing_user:
        return False

    update_result = users.update_one(
        {"_id": user_object_id},
        {"$set": {"full_name": full_name, "age": age, "username": normalized_username}},
    )
    return update_result.matched_count > 0


def delete_user_account(user_id):
    delete_user_result = users.delete_one({"_id": ObjectId(user_id)})
    predictions.delete_many({"user_id": user_id})
    return delete_user_result.deleted_count > 0
