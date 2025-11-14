# API Documentation

Complete API reference for the Candidate-JD Matching System.

Base URL: `http://localhost:8000`

## Table of Contents

1. [Authentication](#authentication)
2. [Core Endpoints](#core-endpoints)
3. [Request/Response Models](#requestresponse-models)
4. [Error Handling](#error-handling)
5. [Usage Examples](#usage-examples)

## Authentication

Currently, the API does not require authentication. For production use, consider adding API key authentication or OAuth.

## Core Endpoints

### Health Check

```
GET /health
```

Check if the API is running and the model is trained.

**Response:**
```json
{
  "status": "healthy",
  "model_trained": true
}
```

---

### Root Information

```
GET /
```

Get API information and available endpoints.

**Response:**
```json
{
  "name": "Candidate-JD Matching System",
  "version": "1.0.0",
  "description": "ML-powered hiring prediction system",
  "endpoints": {
    "predict": "/predict",
    "train": "/train",
    ...
  }
}
```

---

### Get Model Status

```
GET /status
```

Get current training status and model statistics.

**Response:**
```json
{
  "is_trained": true,
  "total_records": 150,
  "selected_count": 45,
  "rejected_count": 105,
  "model_accuracy": 0.87,
  "last_trained": "2025-01-15T10:30:00",
  "feature_names": ["resume_embedding_0", ...]
}
```

---

### Get System Statistics

```
GET /statistics
```

Get comprehensive system statistics.

**Response:**
```json
{
  "database": {
    "total_candidates": 200,
    "total_job_descriptions": 75,
    "total_records": 150,
    "selected_count": 45,
    "rejected_count": 105
  },
  "model": {
    "is_trained": true,
    "total_records": 150,
    "model_accuracy": 0.87,
    ...
  },
  "samples_since_training": 5,
  "needs_retraining": false
}
```

---

### Add Training Record

```
POST /training-records
```

Add a single historical hiring record for model training.

**Request Body:**
```json
{
  "candidate": {
    "name": "John Doe",
    "email": "john@example.com",
    "resume_text": "Experienced Software Engineer...",
    "skills": ["Python", "Django", "AWS"],
    "experience_years": 5.0,
    "education": "MS Computer Science",
    "location": "San Francisco, CA",
    "additional_info": {}
  },
  "job_description": {
    "title": "Senior Backend Engineer",
    "company": "Tech Corp",
    "description": "Looking for an experienced backend engineer...",
    "required_skills": ["Python", "Django", "SQL"],
    "preferred_skills": ["AWS", "Docker"],
    "experience_required": "4+ years",
    "location": "Remote",
    "salary_range": "$120k-$180k",
    "additional_requirements": {}
  },
  "outcome": "selected",
  "notes": "Strong technical skills, good culture fit"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Training record added successfully",
  "record_ids": {
    "candidate_id": "cand_abc123",
    "jd_id": "jd_def456",
    "record_id": "hr_ghi789"
  }
}
```

---

### Add Bulk Training Records

```
POST /training-records/bulk
```

Add multiple historical hiring records at once.

**Request Body:**
```json
{
  "records": [
    {
      "candidate": {...},
      "job_description": {...},
      "outcome": "selected",
      "notes": "..."
    },
    {
      "candidate": {...},
      "job_description": {...},
      "outcome": "rejected",
      "notes": "..."
    }
  ]
}
```

**Response:**
```json
{
  "status": "success",
  "message": "Added 2 out of 2 records",
  "details": {
    "total_records": 2,
    "added_count": 2,
    "failed_count": 0
  }
}
```

---

### Train Model

```
POST /train
```

Manually trigger model training/retraining.

**Response:**
```json
{
  "is_trained": true,
  "total_records": 150,
  "selected_count": 45,
  "rejected_count": 105,
  "model_accuracy": 0.87,
  "last_trained": "2025-01-15T10:30:00",
  "feature_names": [...]
}
```

**Note:** The system automatically retrains when sufficient new data is added. Manual training is usually not necessary.

---

### Predict Match

```
POST /predict
```

Predict hiring success probability for a candidate-JD match.

**Request Body:**
```json
{
  "candidate": {
    "name": "Jane Smith",
    "email": "jane@example.com",
    "resume_text": "Full-stack developer with 6 years...",
    "skills": ["Python", "React", "PostgreSQL"],
    "experience_years": 6.0,
    "education": "BS Computer Science"
  },
  "job_description": {
    "title": "Senior Full-Stack Engineer",
    "description": "Looking for a full-stack engineer...",
    "required_skills": ["Python", "JavaScript", "SQL"],
    "experience_required": "5+ years"
  }
}
```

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
    "semantic_similarity": 0.40,
    "preferred_skills_match": 0.15
  },
  "insights": [
    "Excellent skills alignment with 80% required skills match",
    "Experience level matches requirements",
    "High semantic similarity between resume and job description",
    "Matches 3 out of 4 required skills"
  ]
}
```

**Recommendation Values:**
- `STRONG_MATCH`: success_probability >= 0.75
- `GOOD_MATCH`: success_probability >= 0.60
- `MODERATE_MATCH`: success_probability >= 0.40
- `WEAK_MATCH`: success_probability < 0.40

---

### Predict and Learn

```
POST /predict-and-learn
```

Make a prediction AND optionally add to training data for continuous learning.

**Request Body:**
```json
{
  "candidate": {...},
  "job_description": {...},
  "actual_outcome": "selected",
  "notes": "Great culture fit"
}
```

**Response:**
```json
{
  "prediction": {
    "success_probability": 0.78,
    "confidence": 0.85,
    ...
  },
  "training_record": {
    "candidate_id": "cand_abc123",
    "jd_id": "jd_def456",
    "record_id": "hr_ghi789"
  },
  "continuous_learning": true
}
```

**Note:** If `actual_outcome` is omitted, only prediction is made without adding to training data.

---

### Batch Predict

```
POST /batch-predict
```

Predict matches for multiple candidates against one job description.

**Request Body:**
```json
{
  "candidates": [
    {
      "name": "Candidate 1",
      "email": "c1@example.com",
      "resume_text": "...",
      "skills": [...],
      "experience_years": 5.0
    },
    {
      "name": "Candidate 2",
      "email": "c2@example.com",
      "resume_text": "...",
      "skills": [...],
      "experience_years": 6.0
    }
  ],
  "job_description": {
    "title": "Senior Engineer",
    "description": "...",
    "required_skills": [...],
    "experience_required": "5+ years"
  }
}
```

**Response:**
```json
{
  "total_candidates": 2,
  "predictions": [
    {
      "candidate": {...},
      "prediction": {
        "success_probability": 0.85,
        "recommendation": "STRONG_MATCH",
        ...
      }
    },
    {
      "candidate": {...},
      "prediction": {
        "success_probability": 0.72,
        "recommendation": "GOOD_MATCH",
        ...
      }
    }
  ]
}
```

**Note:** Results are sorted by success_probability in descending order (highest first).

---

### Get Top Candidates

```
POST /top-candidates
```

Get top N candidates for a job description, filtered by minimum probability.

**Request Body:**
```json
{
  "candidates": [...],
  "job_description": {...},
  "top_n": 10,
  "min_probability": 0.5
}
```

**Response:**
```json
{
  "job_description": "Senior Engineer",
  "total_evaluated": 50,
  "top_n": 10,
  "min_probability": 0.5,
  "matched_count": 8,
  "top_candidates": [
    {
      "candidate": {...},
      "prediction": {...}
    },
    ...
  ]
}
```

**Parameters:**
- `top_n`: Maximum number of candidates to return (default: 10)
- `min_probability`: Minimum success probability threshold (default: 0.5)

---

## Request/Response Models

### Candidate

```json
{
  "id": "cand_abc123",  // Optional, auto-generated
  "name": "string",
  "email": "string",
  "resume_text": "string",
  "skills": ["string"],  // Optional
  "experience_years": 0.0,  // Optional
  "education": "string",  // Optional
  "location": "string",  // Optional
  "additional_info": {},  // Optional
  "created_at": "datetime"  // Optional
}
```

### JobDescription

```json
{
  "id": "jd_abc123",  // Optional, auto-generated
  "title": "string",
  "company": "string",  // Optional
  "description": "string",
  "required_skills": ["string"],  // Optional
  "preferred_skills": ["string"],  // Optional
  "experience_required": "string",  // Optional
  "location": "string",  // Optional
  "salary_range": "string",  // Optional
  "additional_requirements": {},  // Optional
  "created_at": "datetime"  // Optional
}
```

### HiringOutcome

Enum values:
- `"selected"`: Candidate was hired
- `"rejected"`: Candidate was not hired
- `"pending"`: Decision pending (not used for training)

## Error Handling

### Error Response Format

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common HTTP Status Codes

- `200 OK`: Request successful
- `400 Bad Request`: Invalid input data or model not trained
- `500 Internal Server Error`: Server error during processing

### Example Error Scenarios

**Model Not Trained:**
```
POST /predict
Status: 400 Bad Request
{
  "detail": "Model not trained. Please train the model first or add training data."
}
```

**Invalid Input:**
```
POST /training-records
Status: 400 Bad Request
{
  "detail": "Invalid outcome value. Must be 'selected', 'rejected', or 'pending'."
}
```

## Usage Examples

### Python (requests library)

```python
import requests

API_URL = "http://localhost:8000"

# Predict for a candidate
prediction = requests.post(
    f"{API_URL}/predict",
    json={
        "candidate": {
            "name": "John Doe",
            "email": "john@example.com",
            "resume_text": "...",
            "skills": ["Python", "AWS"],
            "experience_years": 5.0
        },
        "job_description": {
            "title": "Senior Engineer",
            "description": "...",
            "required_skills": ["Python"]
        }
    }
).json()

print(f"Success Probability: {prediction['success_probability']:.1%}")
```

### cURL

```bash
# Get status
curl http://localhost:8000/status

# Predict match
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "candidate": {...},
    "job_description": {...}
  }'

# Add training record
curl -X POST http://localhost:8000/training-records \
  -H "Content-Type: application/json" \
  -d '{
    "candidate": {...},
    "job_description": {...},
    "outcome": "selected"
  }'
```

### JavaScript (fetch)

```javascript
const response = await fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    candidate: {
      name: "Jane Doe",
      email: "jane@example.com",
      resume_text: "...",
      skills: ["Python", "Django"],
      experience_years: 6.0
    },
    job_description: {
      title: "Senior Backend Engineer",
      description: "...",
      required_skills: ["Python", "Django"]
    }
  })
});

const prediction = await response.json();
console.log(`Success Probability: ${prediction.success_probability}`);
```

## Rate Limiting

Currently, there is no rate limiting. For production use, consider implementing rate limiting using middleware.

## Best Practices

1. **Minimum Training Data**: Add at least 5-10 training records before making predictions
2. **Batch Processing**: Use `/batch-predict` for evaluating multiple candidates efficiently
3. **Continuous Learning**: Use `/predict-and-learn` in production to continuously improve the model
4. **Auto-Retraining**: Let the system auto-retrain; manual training is rarely needed
5. **Rich Resume Text**: Include comprehensive resume text for better feature extraction
6. **Structured Skills**: Provide skills as a list for accurate skills matching

## Interactive Documentation

For interactive API testing, visit: http://localhost:8000/docs

The Swagger UI provides:
- All endpoints with descriptions
- Request/response examples
- Interactive testing interface
- Schema definitions
