import os
import pickle
import tensorflow as tf
from src.models.tf_classifier import TFClassifier
from src.models.tf_sentiment import TFSentiment

class ModelRegistry:
    def __init__(self):
        # 1. Define paths to your model and tokenizer files
        self.paths = {
            "classifier": {
                "model": "models/classifier/saved_model/newsgroups_classifier_model.keras",
                "tokenizer": "models/classifier/saved_model/tokenizer.pkl"
            },
            "sentiment": {
                "model": "models/sentiment/saved_model/sentiment_saved_model.keras",
                "tokenizer": "models/sentiment/saved_model/tokenizer.pkl"
            }
        }

        # 2. Helper to load resources
        self.classifier = self._load_agent("classifier", TFClassifier)
        self.sentiment = self._load_agent("sentiment", TFSentiment)

    def _load_agent(self, key, AgentClass):
        model_path = self.paths[key]["model"]
        token_path = self.paths[key]["tokenizer"]

        # Check existence
        if not os.path.exists(model_path):
            print(f"CRITICAL: Model file missing at {model_path}")
            return None
        
        # Load Tokenizer
        tokenizer = None
        if os.path.exists(token_path):
            with open(token_path, 'rb') as f:
                tokenizer = pickle.load(f)
            print(f"✓ Tokenizer loaded for {key}")
        else:
            print(f"WARNING: No tokenizer found for {key} at {token_path}")

        # Initialize and return the agent
        print(f"✓ Initializing {key} agent...")
        return AgentClass(model_path, tokenizer)

    def get_classifier(self):
        return self.classifier

    def get_sentiment(self):
        return self.sentiment