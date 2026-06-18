import os

content = '''import os
import tensorflow as tf
import numpy as np


class TFSentiment:
    def __init__(self, model_path: str):
        self.model = None
        self.fallback = False

        if not os.path.exists(model_path):
            self.fallback = True
            return

        try:
            self.model = tf.keras.models.load_model(model_path)
        except (OSError, IOError, ValueError, Exception):
            self.fallback = True

    def predict(self, text: str):
        if self.fallback or self.model is None:
            return {
                "sentiment": "neutral",
                "score": 0.5
            }

        try:
            prediction = self.model.predict(text, verbose=0)
            score = float(prediction[0][0]) if len(prediction.shape) > 1 else float(prediction[0])
            sentiment = "positive" if score > 0.5 else "negative"
            return {"sentiment": sentiment, "score": score}
        except Exception:
            return {"sentiment": "neutral", "score": 0.5}
'''

with open('src/models/tf_sentiment.py', 'w') as f:
    f.write(content)
print('Sentiment model updated successfully')
