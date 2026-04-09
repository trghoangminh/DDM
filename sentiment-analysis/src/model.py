import os
import joblib

MODEL_PATH = "model_artifacts/sentiment_model.joblib"

class SentimentModel:
    def __init__(self):
        self.pipeline = None
        self.load_model()

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            self.pipeline = joblib.load(MODEL_PATH)
            print("Model successfully loaded into memory.")
        else:
            self.pipeline = None
            print(f"Warning: Model not found at {MODEL_PATH}. Please train the model first.")

    def predict(self, text: str):
        if not self.pipeline:
            raise ValueError("Model is not loaded. Train it using src/train.py first.")
        
        # predict_proba returns array of shape (n_samples, n_classes)
        # Assuming classes are [0, 1] -> [Negative, Positive]
        probabilities = self.pipeline.predict_proba([text])[0]
        neg_prob = probabilities[0]
        pos_prob = probabilities[1]
        
        # Heuristic for Neutral mapping
        if pos_prob > 0.6:
            sentiment = "Positive"
            confidence = pos_prob
        elif pos_prob < 0.4:
            sentiment = "Negative"
            confidence = neg_prob
        else:
            sentiment = "Neutral"
            # For neutral, confidence is how close it is to 50%
            confidence = 1 - abs(pos_prob - 0.5)

        confidence_pct = round(float(confidence) * 100, 1)
        return sentiment, confidence_pct

# Instantiate a global instance to keep model in memory during app execution
sentiment_model = SentimentModel()
