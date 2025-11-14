# Quick Start Guide

Get up and running with the Candidate-JD Matching System in 5 minutes!

## Option 1: Automated Setup (Recommended)

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup
./setup.sh

# Activate virtual environment
source venv/bin/activate

# Start the API server
python run_server.py
```

In another terminal:

```bash
# Activate virtual environment
source venv/bin/activate

# Run the example
python examples/example_usage.py
```

## Option 2: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file (optional)
cp .env.example .env

# Start the API server
python run_server.py
```

## First Steps

### 1. Check API is Running

Visit: http://localhost:8000

You should see:
```json
{
  "name": "Candidate-JD Matching System",
  "version": "1.0.0",
  ...
}
```

### 2. View Interactive Documentation

Visit: http://localhost:8000/docs

This provides a Swagger UI where you can test all API endpoints.

### 3. Add Training Data

Use the example script or add data manually:

```python
import requests

training_data = {
    "candidate": {
        "name": "John Doe",
        "email": "john@example.com",
        "resume_text": "Senior Software Engineer with 5 years...",
        "skills": ["Python", "Django", "AWS"],
        "experience_years": 5.0
    },
    "job_description": {
        "title": "Senior Backend Engineer",
        "description": "Looking for an experienced backend engineer...",
        "required_skills": ["Python", "Django", "SQL"],
        "experience_required": "4+ years"
    },
    "outcome": "selected"
}

response = requests.post(
    "http://localhost:8000/training-records",
    json=training_data
)
print(response.json())
```

### 4. Train the Model

The model auto-trains, but you can also trigger manually:

```python
response = requests.post("http://localhost:8000/train")
print(response.json())
```

### 5. Make Predictions

```python
prediction_request = {
    "candidate": {
        "name": "Jane Smith",
        "email": "jane@example.com",
        "resume_text": "Full-stack developer with 4 years...",
        "skills": ["Python", "React", "PostgreSQL"],
        "experience_years": 4.0
    },
    "job_description": {
        "title": "Senior Backend Engineer",
        "description": "Looking for an experienced backend engineer...",
        "required_skills": ["Python", "Django", "SQL"],
        "experience_required": "4+ years"
    }
}

response = requests.post(
    "http://localhost:8000/predict",
    json=prediction_request
)
prediction = response.json()

print(f"Success Probability: {prediction['success_probability']:.1%}")
print(f"Recommendation: {prediction['recommendation']}")
```

## What's Happening Behind the Scenes

1. **Feature Extraction**: System converts resumes and JDs into numerical vectors using embeddings
2. **Skills Matching**: Calculates overlap between candidate skills and job requirements
3. **ML Prediction**: Trained model predicts success probability based on patterns from historical data
4. **Continuous Learning**: New hiring decisions improve the model automatically

## Minimum Requirements

- **Python**: 3.8+
- **Training Data**: At least 5 historical records (20+ recommended)
- **Memory**: ~500MB for embedding model
- **Storage**: Minimal (SQLite database + model file)

## Common Issues

### "Model not trained" error
→ Add at least 5 training records via `/training-records` endpoint

### Port already in use
→ Change port in `.env` file: `API_PORT=8001`

### Slow first prediction
→ Normal - loading embedding model takes time initially

## Next Steps

- Add your own historical hiring data
- Integrate with your ATS or hiring workflow
- Use batch prediction to rank multiple candidates
- Enable continuous learning in production

## Support

- Full documentation: See `README.md`
- API docs: http://localhost:8000/docs
- Example usage: `python examples/example_usage.py`

Happy hiring! 🚀
