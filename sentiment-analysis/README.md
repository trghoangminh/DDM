# Real-time Sentiment Analysis Service

This is the MVP (Minimum Viable Product) for a Sentiment Analysis service built for a university final project.

## Project Structure
- `data/`: Contains dataset.
- `model_artifacts/`: Contains saved trained ML models.
- `src/`: Code logic.
  - `train.py`: Data preprocessing and model training code.
  - `model.py`: Logic to load the model.
  - `main.py`: The FastAPI application.

## Quick Start (Local)

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**
   Before running the API, you must train the baseline model.
   ```bash
   python src/train.py
   ```
   *(If you don't have a dataset at `data/dataset.csv`, it will automatically create a small dummy dataset and train on it).*

3. **Run the API**
   ```bash
   uvicorn src.main:app --reload
   ```

4. **Test the API**
   In another terminal, try making a POST request:
   ```bash
   curl -X 'POST' \
     'http://127.0.0.1:8000/predict' \
     -H 'Content-Type: application/json' \
     -d '{
     "text": "I really love this product, it works flawlessly!"
   }'
   ```
   *You can also visit `http://127.0.0.1:8000/docs` in your browser to use the interactive Swagger UI.*

   source venv/bin/activate
python3 src/train.py

uvicorn src.main:app --reload
