import os
import tensorflow as tf
import numpy as np

class TFSentiment:
    def __init__(self, model_path: str, vectorizer):  # Changed 'tokenizer' to 'vectorizer' for clarity
        self.model = None
        self.vectorizer = vectorizer                  # This should be your TextVectorization layer
        self.fallback = False

        print(f"Loading sentiment model from: {model_path}")
        
        if not os.path.exists(model_path):
            self.fallback = True
            return

        try:
            self.model = tf.keras.models.load_model(model_path)
            print("✓ Sentiment model loaded successfully")
        except Exception as e:
            print(f"ERROR loading sentiment model: {e}")
            self.fallback = True

    def predict(self, text: str):
        if self.fallback or self.model is None or self.vectorizer is None:
            return {"sentiment": "neutral", "score": 0.5}

        try:
            # CORRECTION: Call the vectorizer layer directly on the input text.
            # The layer handles both tokenization and padding (if configured) internally.
            vectorized_text = self.vectorizer(tf.constant([text]))
            
            # 4. Predict
            prediction = self.model.predict(vectorized_text, verbose=0)
            score = float(prediction[0][0])
            sentiment = "positive" if score >= 0.5 else "negative"

            return {"sentiment": sentiment, "score": round(score, 4)}

        except Exception as e:
            print(f"ERROR during sentiment prediction: {e}")
            return {"sentiment": "neutral", "score": 0.5}