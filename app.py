"""
MindCare - Mental Health Support Chatbot
Author : Satkarsh Dwivedi (Enrollment No. 03618011923), B.Tech AIDS
Guide  : Ms. Muntaha Rouf

A Flask web app that detects the user's emotion with a Hugging Face
transformer model, keeps short-term conversational context, and replies
with empathetic messages and evidence-based coping strategies.
"""
import json
import os
import random
import re
import uuid
from collections import deque

from flask import Flask, jsonify, request, send_from_directory, session

from emotion import EmotionDetector

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "mindcare-dev-key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "knowledge.json"), encoding="utf-8") as f:
    KB = json.load(f)

detector = EmotionDetector()
CONTEXT_WINDOW = 6                     # messages remembered per user
MEMORY: dict[str, deque] = {}          # session id -> recent turns

CRISIS_PATTERNS = [re.compile(p, re.I) for p in KB["crisis"]["patterns"]]


def get_memory() -> deque:
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    return MEMORY.setdefault(session["sid"], deque(maxlen=CONTEXT_WINDOW))


def is_crisis(text: str) -> bool:
    return any(p.search(text) for p in CRISIS_PATTERNS)


def detect_topic(text: str) -> str | None:
    low = text.lower()
    for topic, words in KB["topics"].items():
        if any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in words):
            return topic
    return None


def mood_trend(memory: deque) -> str | None:
    """Contextual understanding: notice a persistent negative mood."""
    negatives = {"sadness", "fear", "anger", "disgust"}
    recent = [t["emotion"] for t in memory if t["role"] == "user"][-3:]
    if len(recent) == 3 and all(e in negatives for e in recent):
        return KB["trend_negative"]
    return None


def build_reply(text: str, memory: deque) -> dict:
    if is_crisis(text):
        return {"reply": KB["crisis"]["reply"], "emotion": "crisis",
                "confidence": 1.0, "crisis": True}

    emotion, score = detector.predict(text)
    entry = KB["emotions"].get(emotion, KB["emotions"]["neutral"])
    parts = [random.choice(entry["empathy"])]

    topic = detect_topic(text)
    if topic:
        parts.append(KB["topic_replies"][topic])

    trend = mood_trend(memory)
    if trend:
        parts.append(trend)

    if entry.get("strategies"):
        parts.append("Here is something you could try: " +
                     random.choice(entry["strategies"]))
    parts.append(random.choice(entry["follow_up"]))
    return {"reply": " ".join(parts), "emotion": emotion,
            "confidence": round(score, 3), "crisis": False}


@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE_DIR, "templates"), "index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """Emotion detection only; the web UI builds the conversation flow."""
    text = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400
    emotion, score = detector.predict(text)
    return jsonify({"emotion": emotion, "confidence": round(score, 3),
                    "crisis": is_crisis(text), "model": detector.backend})


@app.route("/chat", methods=["POST"])
def chat():
    text = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not text:
        return jsonify({"error": "Empty message"}), 400
    memory = get_memory()
    result = build_reply(text, memory)
    memory.append({"role": "user", "text": text, "emotion": result["emotion"]})
    memory.append({"role": "bot", "text": result["reply"], "emotion": None})
    return jsonify(result)


@app.route("/reset", methods=["POST"])
def reset():
    get_memory().clear()
    return jsonify({"status": "cleared"})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": detector.backend})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
