from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import sys
import os

# Ensure src module is in path so we can import model locally
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from model import sentiment_model

app = FastAPI(
    title="Real-time Sentiment Analysis API",
    description="A simple API to predict sentiment (Positive/Negative) of input text.",
    version="1.0.0"
)

# Pydantic schemas for request/response validation
class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=2, description="The text to analyze")

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float

@app.get("/")
def serve_ui():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    return FileResponse(html_path)

@app.get("/health")
def health_check():
    return {"status": "healthy", "message": "Sentiment Analysis API is running."}

@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(request: SentimentRequest):
    try:
        sentiment, confidence = sentiment_model.predict(request.text)
        return SentimentResponse(sentiment=sentiment, confidence=confidence)
    except ValueError as e:
        # Handling the case where model is not trained/loaded
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        # Fallback error mapping
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")
