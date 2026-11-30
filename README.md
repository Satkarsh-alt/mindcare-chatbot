# MindCare – Mental Health Support Chatbot

An NLP-based chatbot that provides emotional support and coping strategies.

**Live demo (browser version):** https://satkarsh-alt.github.io/mindcare-chatbot/

Minor Project, B.Tech Artificial Intelligence & Data Science (AIDS)
**Developed by:** Satkarsh Dwivedi (Enrollment No. 03618011923)
**Guide:** Ms. Muntaha Rouf

> MindCare is an academic project and is **not** a substitute for professional mental health care.
> In India, call **Tele-MANAS 14416** (24x7) or **112** in an emergency.

## What you can do in the app
- **Talk** – a supportive chat that senses your emotion, recognises topics like exams, sleep, family and loneliness, offers quick-reply buttons and a guided "talk it through" conversation.
- **Breathe** – an animated breathing guide (calm breath, box breathing, 4-7-8).
- **Ground** – the 5-4-3-2-1 grounding exercise for anxiety and panic.
- **Reframe a thought** – a CBT thought record with 8 common thinking traps explained.
- **Mood tracker** – daily check-ins with a mood chart and patterns (saved on your device).
- **Get help** – Indian helplines (Tele-MANAS 14416, KIRAN, 112) and a personal safety plan.

## NLP features
- **Sentiment / emotion analysis** – a Hugging Face transformer (`j-hartmann/emotion-english-distilroberta-base`, PyTorch) classifies each message into 7 emotions: anger, disgust, fear, joy, neutral, sadness and surprise.
- **Contextual understanding** – remembers the last few turns of each session, detects topics (exams, sleep, relationships, work) and notices when a negative mood persists.
- **Empathetic response generation** – combines an empathetic opening, a topic-specific tip, an evidence-based coping strategy (CBT reframing, 4-7-8 breathing, 5-4-3-2-1 grounding, etc.) and a follow-up question.
- **Safety layer** – crisis phrases are checked *before* any model runs and always return Indian helpline numbers.
- **Graceful fallback** – if the transformer model cannot load, a keyword lexicon is used so the app still runs.

## Tech stack
Python · Flask · Hugging Face Transformers · PyTorch · HTML/CSS/JavaScript

## Project structure
```
app.py            Flask server, context memory, response generation
emotion.py        Emotion detector (transformer + lexicon fallback)
knowledge.json    Empathy lines, coping strategies, topics, crisis protocol
templates/        Web chat interface
docs/             Static browser version hosted on GitHub Pages
```

## Run locally
```bash
pip install -r requirements.txt
python app.py
# open http://localhost:5000
```
The model (~330 MB) downloads automatically on first run. Without it, the lexicon fallback is used.

## API
| Method | Route    | Description                        |
|--------|----------|------------------------------------|
| POST   | `/analyze` | `{"message": "..."}` → emotion, confidence (used by the web UI) |
| POST   | `/chat`  | `{"message": "..."}` → reply, emotion, confidence |
| POST   | `/reset` | Clears the conversation context    |
| GET    | `/health`| Shows which emotion backend is active |

## License
MIT © 2026 Satkarsh Dwivedi
