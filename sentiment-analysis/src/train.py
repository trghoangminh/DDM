import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = "data/dataset.csv"
MODEL_DIR = "model_artifacts"
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.joblib")

def load_data():
    """
    Loads dataset. If not found, creates a generic minimal dataset 
    so the code runs out-of-the-box for MVP illustration.
    """
    if os.path.exists(DATA_PATH):
        print("Loading data from disk...")
        df = pd.read_csv(DATA_PATH)
    else:
        print("Dataset not found! Creating a minimal dummy dataset for MVP...")
        os.makedirs("data", exist_ok=True)
        # 1: Positive, 0: Negative
        data = {
            "text": [
                "I absolutely loved this product, it's amazing!",
                "Terrible experience, completely broken and useless.",
                "Works fine, but nothing special.",
                "Best service I have ever used. Highly recommend.",
                "Worst thing I ever bought, a total waste of money.",
                "It gets the job done, decent quality."
            ],
            "label": [1, 0, 1, 1, 0, 1] 
        }
        df = pd.DataFrame(data)
        df.to_csv(DATA_PATH, index=False)
    
    return df['text'], df['label']

def train():
    print("--- Starting Training Pipeline ---")
    X, y = load_data()
    
    # Simple predefined train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create an ML Pipeline using TF-IDF and Logistic Regression
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english', max_features=1000)),
        ('clf', LogisticRegression(random_state=42))
    ])
    
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    predictions = pipeline.predict(X_test)
    print(classification_report(y_test, predictions, target_names=["Negative", "Positive"]))
    
    print(f"Saving model to {MODEL_PATH}...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print("Training complete!")

if __name__ == "__main__":
    train()
