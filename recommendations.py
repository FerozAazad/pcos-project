GENERAL_POSITIVE = [
    "Consult a gynecologist as soon as possible for proper diagnosis.",
    "Get a fasting insulin and glucose tolerance test done.",
    "Follow a low glycemic index diet — avoid white rice, sugar, and processed foods.",
    "Exercise at least 30 minutes daily — walking, yoga, or cycling recommended.",
    "Maintain a healthy BMI — even 5-10% weight loss can significantly reduce PCOS symptoms.",
    "Track your menstrual cycle every month using an app or diary.",
    "Retest AMH, LH, and FSH hormone levels every 6 months.",
    "Reduce stress — practice meditation or breathing exercises daily.",
    "Sleep at least 7-8 hours per night — poor sleep worsens hormonal imbalance.",
    "Avoid smoking and alcohol completely.",
]

GENERAL_NEGATIVE = [
    "Your result is negative but maintain a healthy lifestyle to prevent future risk.",
    "Exercise regularly — at least 30 minutes 5 days a week.",
    "Eat a balanced diet rich in vegetables, whole grains, and lean protein.",
    "Get an annual hormonal checkup to monitor your reproductive health.",
    "Maintain a healthy weight — obesity increases PCOS risk significantly.",
    "Reduce stress and get adequate sleep every night.",
    "If you notice irregular periods, unexpected weight gain, or excess hair growth, consult a doctor.",
]

SYMPTOM_ADVICE = {
    "Weight gain(Y/N)": {
        "title": "Weight Gain Detected",
        "advice": "Weight gain in PCOS is often linked to insulin resistance. "
                  "Follow a low carb diet, reduce sugar intake, and consult an "
                  "endocrinologist alongside your gynecologist."
    },
    "hair growth(Y/N)": {
        "title": "Excess Hair Growth (Hirsutism) Detected",
        "advice": "Unwanted hair growth is caused by high androgen levels. "
                  "A dermatologist can recommend laser hair removal or topical treatments. "
                  "Anti-androgen medications may be prescribed by your doctor."
    },
    "Skin darkening (Y/N)": {
        "title": "Skin Darkening Detected",
        "advice": "Skin darkening around the neck and underarms (Acanthosis Nigricans) "
                  "is a sign of insulin resistance. Get a fasting glucose test and "
                  "consult a dermatologist for topical treatments."
    },
    "Hair loss(Y/N)": {
        "title": "Hair Loss Detected",
        "advice": "Hair thinning or loss in PCOS is due to high androgen levels affecting "
                  "hair follicles. Consult a dermatologist for a scalp examination. "
                  "Iron and Vitamin D levels should also be checked."
    },
    "Pimples(Y/N)": {
        "title": "Acne / Pimples Detected",
        "advice": "Hormonal acne in PCOS is linked to high androgens causing excess sebum. "
                  "Avoid oily and fast foods. A dermatologist can recommend hormonal "
                  "acne treatments. Do not self-medicate with antibiotics."
    },
    "Fast food (Y/N)": {
        "title": "High Fast Food Consumption",
        "advice": "Regular fast food intake increases insulin resistance and worsens PCOS. "
                  "Switch to home-cooked meals, reduce fried and processed foods, "
                  "and increase fibre intake through vegetables and lentils."
    },
    "Reg.Exercise(Y/N)": {
        "title": "Lack of Regular Exercise",
        "advice": "Lack of exercise worsens insulin resistance and hormonal imbalance. "
                  "Start with 20-30 minutes of walking daily. Strength training "
                  "2-3 times per week is especially beneficial for PCOS management."
    },
}


def generate_recommendations(prediction, inputs):
    result = {
        "is_positive": prediction == 1,
        "general": [],
        "symptom_specific": [],
    }

    if prediction == 1:
        result["general"] = GENERAL_POSITIVE
    else:
        result["general"] = GENERAL_NEGATIVE

    if prediction == 1:
        for feature, advice in SYMPTOM_ADVICE.items():
            value = inputs.get(feature, "0")
            if str(value) == "1":
                result["symptom_specific"].append(advice)

    return result
