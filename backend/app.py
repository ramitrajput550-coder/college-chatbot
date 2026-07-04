"""
College Query Chatbot - Flask Backend
---------------------------------------
Ye Flask app ek /chat API endpoint provide karta hai jo:
1. User ka message leta hai
2. Trained ML model se uska intent predict karta hai
3. Us intent ke hisaab se pre-defined response bhejta hai

Pehle train_model.py run karo, phir ye app.py chalao.
"""

import json
import pickle
import random
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Frontend se cross-origin requests allow karne ke liye

# Model aur vectorizer load karo (train_model.py se generate hue the)
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Intents data load karo (responses ke liye)
with open("intents.json", "r", encoding="utf-8") as f:
    intents_data = json.load(f)

# Tag -> responses ka quick lookup dictionary banao
responses_map = {
    intent["tag"]: intent["responses"] for intent in intents_data["intents"]
}

# Confidence threshold - agar model confident nahi hai to "unknown" treat karo
CONFIDENCE_THRESHOLD = 0.15

# Fees intent ke liye course-specific responses (jab user specific course poochta hai)
COURSE_FEES = {
    "bca": "BCA (Regular, 3 saal) ki fees LPU mein approx ₹80,000/semester hai — total ₹4.8 Lakh poore course ke liye. Specialized BCA (Data Science/AI-ML/Cyber Security) ki fees ₹1.2 Lakh/semester hai — total ₹7.2 Lakh. LPUNEST score ke basis pe 30-50% tak scholarship discount mil sakta hai.",
    "mca": "MCA (2 saal) ki fees LPU mein approx ₹78,000/semester + ₹2,500 exam fee hai — total approx ₹3.2 Lakh poore course ke liye. LPUNEST score ke basis pe scholarship discount bhi milta hai.",
    "btech": "B.Tech CSE (4 saal) ki base fees LPU mein approx ₹1.2 Lakh/semester hai — total ₹9.6 Lakh poore course ke liye. Specialized/advanced branches (AI, Data Science, etc.) ki fees ₹1.5-4.5 Lakh/semester tak ja sakti hain.",
}


def get_fees_response(user_message: str, default_response: str) -> str:
    """Agar user ne specific course (bca/mca/btech) mention kiya hai, uski fees dedo.
    Warna sab courses ki fees ek saath dikhao."""
    msg = user_message.lower()
    if "bca" in msg:
        return COURSE_FEES["bca"]
    if "mca" in msg:
        return COURSE_FEES["mca"]
    if "btech" in msg or "b.tech" in msg or "b tech" in msg:
        return COURSE_FEES["btech"]
    return default_response


def predict_intent(user_message: str):
    """User ke message ka intent predict karta hai model ki help se."""
    message_vector = vectorizer.transform([user_message.lower()])
    predicted_tag = model.predict(message_vector)[0]

    # Prediction probabilities check karo confidence ke liye
    probabilities = model.predict_proba(message_vector)[0]
    max_confidence = max(probabilities)

    if max_confidence < CONFIDENCE_THRESHOLD:
        return "unknown"

    return predicted_tag


@app.route("/chat", methods=["POST"])
def chat():
    """Main chat endpoint - frontend se yahan POST request aayegi."""
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"response": "Kuch to likho! 🙂"})

    tag = predict_intent(user_message)
    response_options = responses_map.get(tag, responses_map["unknown"])
    bot_response = random.choice(response_options)

    # Agar fees ke baare mein poocha hai, to check karo specific course mention hua hai ya nahi
    if tag == "fees":
        bot_response = get_fees_response(user_message, bot_response)

    return jsonify({"response": bot_response, "intent": tag})


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "College Chatbot backend is running ✅"})

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
