import numpy as np
import pickle
from tensorflow.keras.models import load_model

class SentimentAgent:
    def __init__(self, registry=None):
        print("✓ Initializing sentiment agent...")
        self.model = None  # Always define it, even as None
        self.tokenizer = None

        # 1. Try Loading from Registry
        if registry is not None and hasattr(registry, 'get_sentiment_model'):
            self.model = registry.get_sentiment_model()
            self.tokenizer = registry.get_tokenizer()
            print("✓ Sentiment model loaded from registry.")
        
        # 2. Fallback: Load manually
        if self.model is None:
            model_path = r"models/sentiment/saved_model/sentiment_saved_model.keras"
            tokenizer_path = r"models/sentiment/saved_model/tokenizer.pkl"
            
            try:
                self.model = load_model(model_path)
                with open(tokenizer_path, 'rb') as f:
                    self.tokenizer = pickle.load(f)
                print("✓ Sentiment model/tokenizer loaded from disk.")
            except Exception as e:
                print(f"Error loading sentiment files: {e}")

    async def __call__(self, state: dict) -> dict:
        # Check if model is actually loaded
        if self.model is None:
            return {"error": "Sentiment model not initialized"}

        text = state.get("input_text", "")
        
        # Preprocess using the layer/tokenizer
        input_data = self.tokenizer(np.array([text]))
        
        # Predict
        prediction = self.model.predict(input_data)
        
        score = float(prediction[0][0])
        label = "positive" if score > 0.5 else "negative"

        return {"sentiment": {"score": score, "label": label}}