import os
import tensorflow as tf
import numpy as np

class TFClassifier:
    def __init__(self, model_path: str, tokenizer):
        self.model = None
        self.tokenizer = tokenizer
        self.fallback = False
        self.max_len = 100 # Ensure this matches your training!

        print(f"Loading classifier model from: {model_path}")

        if not os.path.exists(model_path):
            print("ERROR: Classifier model file not found")
            self.fallback = True
            return

        try:
            self.model = tf.keras.models.load_model(model_path)
            print("✓ Classifier model loaded successfully")
        except Exception as e:
            print(f"ERROR loading classifier model: {e}")
            self.fallback = True

    def predict(self, text: str):
        print("\n========== CLASSIFIER MODEL ==========")
        print("Input Text:", text)

        # 1. Fallback check
        if self.fallback or self.model is None or self.tokenizer is None:
            print("WARNING: Using fallback classifier response")
            return {"classification": "Unknown", "confidence": 0.0}

        try:
            # 2. Tokenize and Pad
            seq = self.tokenizer.texts_to_sequences([text])
            padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=self.max_len)

            # 3. Predict
            prediction = self.model.predict(padded, verbose=0)
            print("Raw Prediction:", prediction)

            probs = prediction[0] if len(prediction.shape) > 1 else prediction
            class_id = int(np.argmax(probs))
            confidence = float(np.max(probs))

            # 4. MAP ID TO LABEL
            # UPDATE THIS LIST to match the exact order of labels in your training!
            # Example: If index 0 was 'politics', 1 was 'sports', etc.
            labels = ["politics", "sports", "technology", "entertainment"] 
            
            label_name = labels[class_id] if class_id < len(labels) else "Unknown"

            result = {
                "classification": label_name, 
                "confidence": round(confidence, 4)
            }

            print("Final Result:", result)
            return result

        except Exception as e:
            print(f"ERROR during classifier prediction: {e}")
            return {"classification": "Unknown", "confidence": 0.0}