# Candidate-JD Matching System

An intelligent, ML-powered system that predicts hiring success probability by learning patterns from historical candidate selections and job descriptions. The system continuously learns and improves from every hiring decision.

## Features

- **Pattern Learning**: Automatically identifies patterns in successful hires across different job requirements
- **Probability Scoring**: Generates success probability scores (0-1) for candidate-JD matches
- **Continuous Learning**: Learns from every new hiring decision and automatically retrains
- **Smart Insights**: Provides actionable insights about skills match, experience alignment, and semantic similarity
- **Batch Processing**: Evaluate multiple candidates against a JD and rank them
- **Auto-Retraining**: Automatically retrains when sufficient new data is available
- **RESTful API**: Complete REST API for easy integration

## How It Works

1. **Training Phase**: System learns from historical hiring data (candidates + JDs + outcomes)
2. **Feature Extraction**: Uses sentence embeddings to understand resume and JD content
3. **Pattern Recognition**: ML model identifies what makes a successful hire for different requirements
4. **Prediction**: For new candidates, generates probability scores based on learned patterns
5. **Continuous Learning**: Each new hiring decision improves the model

## Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file (optional - system works without API keys)
cp .env.example .env
```

### Running the API

```bash
# Start the API server
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

Interactive API documentation: `http://localhost:8000/docs`

## API Endpoints

### Core Endpoints

#### 1. Add Training Data
```bash
POST /training-records
```
Add historical hiring decisions to train the model.

**Example:**
```json
{
  "candidate": {
    "name": "John Doe",
    "email": "john@example.com",
    "resume_text": "Experienced Software Engineer with 5 years in Python...",
    "skills": ["Python", "Machine Learning", "AWS"],
    "experience_years": 5.0,
    "education": "MS Computer Science"
  },
  "job_description": {
    "title": "Senior ML Engineer",
    "description": "Looking for an experienced ML engineer...",
    "required_skills": ["Python", "Machine Learning", "TensorFlow"],
    "experience_required": "5+ years"
  },
  "outcome": "selected"
}
```

#### 2. Predict Match
```bash
POST /predict
```
Predict success probability for a candidate-JD match.

**Response:**
```json
{
  "success_probability": 0.78,
  "confidence": 0.85,
  "recommendation": "STRONG_MATCH",
  "match_score": 0.82,
  "feature_importance": {
    "skills_match": 0.35,
    "experience_match": 0.25,
    "semantic_similarity": 0.40
  },
  "insights": [
    "Excellent skills alignment with 80% required skills match",
    "Experience level matches requirements"
  ]
}
```

#### 3. Predict and Learn
```bash
POST /predict-and-learn
```
Make a prediction AND add to training data (continuous learning).

#### 4. Batch Predict
```bash
POST /batch-predict
```
Evaluate multiple candidates against one JD, ranked by probability.

#### 5. Get Top Candidates
```bash
POST /top-candidates
```
Get top N candidates filtered by minimum probability threshold.

#### 6. Train Model
```bash
POST /train
```
Manually trigger model training (usually auto-trains).

#### 7. Get Status
```bash
GET /status
```
Get model training status and statistics.

## Usage Examples

### Python Client Example

```python
import requests

API_URL = "http://localhost:8000"

# 1. Add training data
training_data = {
    "candidate": {
        "name": "Jane Smith",
        "email": "jane@example.com",
        "resume_text": "Senior Python developer with 8 years of experience...",
        "skills": ["Python", "Django", "PostgreSQL", "AWS"],
        "experience_years": 8.0
    },
    "job_description": {
        "title": "Senior Backend Engineer",
        "description": "We need a senior backend engineer...",
        "required_skills": ["Python", "Django", "SQL"],
        "experience_required": "5+ years"
    },
    "outcome": "selected"
}

response = requests.post(f"{API_URL}/training-records", json=training_data)
print(response.json())

# 2. Predict for a new candidate
prediction_request = {
    "candidate": {
        "name": "Bob Johnson",
        "email": "bob@example.com",
        "resume_text": "Full-stack developer with 6 years experience...",
        "skills": ["Python", "React", "PostgreSQL"],
        "experience_years": 6.0
    },
    "job_description": {
        "title": "Senior Backend Engineer",
        "description": "We need a senior backend engineer...",
        "required_skills": ["Python", "Django", "SQL"],
        "experience_required": "5+ years"
    }
}

response = requests.post(f"{API_URL}/predict", json=prediction_request)
prediction = response.json()

print(f"Success Probability: {prediction['success_probability']:.2%}")
print(f"Recommendation: {prediction['recommendation']}")
print(f"Insights: {prediction['insights']}")
```

### Bulk Training Data

```python
# Add multiple historical records
bulk_data = {
    "records": [
        {
            "candidate": {...},
            "job_description": {...},
            "outcome": "selected"
        },
        # ... more records
    ]
}

response = requests.post(f"{API_URL}/training-records/bulk", json=bulk_data)
```

### Batch Candidate Evaluation

```python
# Evaluate multiple candidates for one job
batch_request = {
    "candidates": [
        {"name": "Candidate 1", "resume_text": "...", ...},
        {"name": "Candidate 2", "resume_text": "...", ...},
        # ... more candidates
    ],
    "job_description": {
        "title": "Senior Engineer",
        "description": "...",
        ...
    }
}

response = requests.post(f"{API_URL}/batch-predict", json=batch_request)
predictions = response.json()

# Results are sorted by success_probability (highest first)
for pred in predictions['predictions'][:5]:  # Top 5
    print(f"{pred['candidate']['name']}: {pred['prediction']['success_probability']:.2%}")
```

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         FastAPI Application                  │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Training   │  │  Prediction  │  │    Batch     │     │
│  │  Endpoints   │  │  Endpoints   │  │  Processing  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
         ┌───────────────────────────────┐
         │  CandidateMatchingService     │
         │  (Main orchestration layer)   │
         └───────────┬───────────────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
         ▼                       ▼
┌──────────────────┐    ┌──────────────────┐
│  Database        │    │  HiringPredictor │
│  (SQLite)        │    │  (ML Model)      │
│                  │    │                  │
│  - Candidates    │    │  - Random Forest │
│  - JDs           │    │  - Calibration   │
│  - Outcomes      │    │  - Auto-retrain  │
└──────────────────┘    └────────┬─────────┘
                                 │
                                 ▼
                        ┌──────────────────┐
                        │ FeatureExtractor │
                        │                  │
                        │ - Embeddings     │
                        │ - Skills Match   │
                        │ - Experience     │
                        └──────────────────┘
```

## Key Components

### 1. Feature Extraction
- **Text Embeddings**: Uses sentence-transformers for semantic understanding
- **Skills Matching**: Calculates overlap between candidate and JD skills
- **Experience Matching**: Evaluates experience level alignment
- **Semantic Similarity**: Measures conceptual similarity between resume and JD

### 2. ML Model
- **Algorithm**: Ensemble methods (Random Forest, Gradient Boosting, Logistic Regression)
- **Auto-selection**: Chooses best model via cross-validation
- **Calibration**: Calibrated probabilities for reliable confidence scores
- **Continuous Learning**: Auto-retrains when 10% new data or 20+ new samples

### 3. Prediction Output
- **Success Probability**: 0-1 score for hiring success
- **Confidence**: Model's confidence in the prediction
- **Recommendation**: STRONG_MATCH, GOOD_MATCH, MODERATE_MATCH, WEAK_MATCH
- **Feature Importance**: What factors drove the prediction
- **Insights**: Human-readable explanations

## Configuration

Edit `.env` file for configuration:

```bash
# Embedding model (default works without API keys)
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Paths
ML_MODEL_PATH=./models/hiring_model.pkl
DATABASE_PATH=./data/hiring_data.db

# API
API_HOST=0.0.0.0
API_PORT=8000

# Optional: API keys for enhanced features (not required)
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
```

## Minimum Training Data

- **Minimum**: 5 historical records to train
- **Recommended**: 20+ records for good accuracy
- **Optimal**: 100+ records for best performance

The system automatically handles class imbalance (more rejections than selections).

## Continuous Learning Workflow

1. **Initial Training**: Add historical hiring data → Train model
2. **Production Use**: Predict for new candidates
3. **Feedback Loop**: When hiring decision is made → Add to training data
4. **Auto-Retrain**: System automatically retrains when needed
5. **Improved Predictions**: Model gets better with each decision

## API Testing

Use the interactive Swagger UI at `http://localhost:8000/docs`

Or use curl:

```bash
# Check status
curl http://localhost:8000/status

# Get statistics
curl http://localhost:8000/statistics

# Health check
curl http://localhost:8000/health
```

## Project Structure

```
candidate-resume-training/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── models.py            # Pydantic models
│   ├── database.py          # SQLite database layer
│   ├── feature_extractor.py # Feature extraction
│   ├── ml_model.py          # ML training & prediction
│   └── service.py           # Main service orchestration
├── data/                    # Database (auto-created)
├── models/                  # Trained models (auto-created)
├── examples/                # Example scripts
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Advanced Features

### Custom Model Selection
The system automatically selects the best ML algorithm, but you can customize:
- Random Forest (default)
- Gradient Boosting
- Logistic Regression

### Feature Importance Analysis
Get detailed breakdown of which features contribute most to predictions.

### Batch Processing
Efficiently process hundreds of candidates against a JD.

### Filtering & Ranking
Filter candidates by minimum probability and get top N matches.

## Performance

- **Prediction Speed**: < 100ms per candidate
- **Batch Processing**: ~50-100 candidates/second
- **Model Training**: Scales linearly with data size
- **Storage**: Minimal (SQLite + pickled model)

## Troubleshooting

### Model Not Trained Error
```
Error: "Model not trained. Please train the model first or add training data."
```
**Solution**: Add at least 5 training records via `/training-records` endpoint.

### Low Accuracy
**Solution**: Add more diverse training data. Aim for 50+ records with balanced outcomes.

### Slow Predictions
**Solution**: First prediction loads the embedding model. Subsequent predictions are fast.

## Future Enhancements

- [ ] Support for custom LLM-based feature extraction (using provided API keys)
- [ ] A/B testing for model comparison
- [ ] Explainability dashboard
- [ ] Integration with ATS systems
- [ ] Support for resume PDFs
- [ ] Multi-language support

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a PR.

## Support

For issues and questions, please open a GitHub issue.
