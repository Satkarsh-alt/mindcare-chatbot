"""Emotion / sentiment detection.

Primary backend: Hugging Face transformer
  j-hartmann/emotion-english-distilroberta-base (7 classes:
  anger, disgust, fear, joy, neutral, sadness, surprise), run on PyTorch.
Fallback backend: a small keyword lexicon, used when transformers/torch
are not installed, so the app still runs on low-resource machines.
"""

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

LEXICON = {
    "sadness": ["sad", "down", "depressed", "lonely", "alone", "cry", "hopeless",
                "empty", "worthless", "loser", "miss", "hurt", "tired of"],
    "fear": ["anxious", "anxiety", "scared", "afraid", "nervous", "panic",
             "worried", "worry", "stress", "stressed", "overthinking", "tense"],
    "anger": ["angry", "mad", "furious", "annoyed", "irritated", "hate",
              "frustrated", "unfair"],
    "joy": ["happy", "great", "good", "excited", "glad", "better", "proud",
            "grateful", "relieved", "awesome"],
    "disgust": ["disgusted", "gross", "ashamed", "sick of"],
    "surprise": ["shocked", "surprised", "unexpected", "wow"],
}


class EmotionDetector:
    def __init__(self):
        self.pipe = None
        self.backend = "lexicon"
        try:
            from transformers import pipeline
            self.pipe = pipeline("text-classification", model=MODEL_NAME,
                                 framework="pt", top_k=1)
            self.backend = MODEL_NAME
        except Exception as exc:  # model/library unavailable
            print(f"[MindCare] Transformer unavailable ({exc}); using lexicon.")

    def predict(self, text: str) -> tuple[str, float]:
        if self.pipe is not None:
            out = self.pipe(text[:512])
            best = out[0][0] if isinstance(out[0], list) else out[0]
            return best["label"].lower(), float(best["score"])
        return self._lexicon(text)

    @staticmethod
    def _lexicon(text: str) -> tuple[str, float]:
        low = text.lower()
        scores = {e: sum(w in low for w in words) for e, words in LEXICON.items()}
        if any(w in low for w in ("not happy", "not good", "not okay", "not ok")):
            scores["sadness"] += 2
            scores["joy"] = 0
        emotion = max(scores, key=scores.get)
        total = sum(scores.values())
        if total == 0:
            return "neutral", 0.5
        return emotion, round(scores[emotion] / total, 3)
