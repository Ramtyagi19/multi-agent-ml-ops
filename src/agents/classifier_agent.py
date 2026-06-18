import tensorflow as tf
from tensorflow.keras.models import load_model
import os
from langchain_core.runnables import RunnableLambda

class ClassifierAgent:
    def __init__(self, registry=None):
        self.model = None
        model_path = "models/classifier/saved_model/newsgroups_classifier_model.keras"
        if os.path.exists(model_path):
            self.model = load_model(model_path)
            print("✓ Model loaded successfully.")

    async def __call__(self, state: dict) -> dict:
        if self.model is None:
            return {"classification": {"error": "Model not loaded"}}

        text = state.get("input_text", "")
        
        try:
            # 1. Use tf.constant to create a tensor of strings.
            # This is the safest way to provide input for models with 
            # embedded TextVectorization layers.
            input_tensor = tf.constant([text], dtype=tf.string)
            
            # 2. Predict
            prediction = self.model.predict(input_tensor)
            
            # 3. Format result
            class_idx = int(prediction.argmax(axis=1)[0])
            confidence = float(prediction.max(axis=1)[0])

            return {
                "classification": {
                    "class_index": class_idx,
                    "confidence": confidence
                }
            }
        except Exception as e:
            return {"classification": {"error": f"Prediction failed: {str(e)}"}}