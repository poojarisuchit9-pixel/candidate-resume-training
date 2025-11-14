"""
FastAPI application for candidate-JD matching system
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Optional
from pydantic import BaseModel
import os
from dotenv import load_dotenv

from .models import (
    Candidate,
    JobDescription,
    HiringRecord,
    HiringOutcome,
    PredictionRequest,
    PredictionResponse,
    TrainingStatus
)
from .service import CandidateMatchingService

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Candidate-JD Matching System",
    description="ML-powered system for predicting hiring success based on historical data",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize service
DB_PATH = os.getenv("DATABASE_PATH", "./data/hiring_data.db")
MODEL_PATH = os.getenv("ML_MODEL_PATH", "./models/hiring_model.pkl")
service = CandidateMatchingService(db_path=DB_PATH, model_path=MODEL_PATH)


# Request/Response models
class TrainingRecordRequest(BaseModel):
    """Request to add a training record"""
    candidate: Candidate
    job_description: JobDescription
    outcome: HiringOutcome
    notes: Optional[str] = None


class BulkTrainingRequest(BaseModel):
    """Request to add multiple training records"""
    records: List[TrainingRecordRequest]


class BatchPredictRequest(BaseModel):
    """Request to predict for multiple candidates"""
    candidates: List[Candidate]
    job_description: JobDescription


class TopCandidatesRequest(BaseModel):
    """Request to get top candidates"""
    candidates: List[Candidate]
    job_description: JobDescription
    top_n: int = 10
    min_probability: float = 0.5


class PredictAndLearnRequest(BaseModel):
    """Request to predict and optionally add to training data"""
    candidate: Candidate
    job_description: JobDescription
    actual_outcome: Optional[HiringOutcome] = None
    notes: Optional[str] = None


# API Endpoints

@app.get("/")
def read_root():
    """Root endpoint with API information"""
    return {
        "name": "Candidate-JD Matching System",
        "version": "1.0.0",
        "description": "ML-powered hiring prediction system",
        "endpoints": {
            "predict": "/predict",
            "train": "/train",
            "add_record": "/training-records",
            "status": "/status",
            "statistics": "/statistics"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_match(request: PredictionRequest):
    """
    Predict hiring success probability for a candidate-JD match

    This endpoint evaluates a candidate against a job description and returns:
    - Success probability (0-1)
    - Confidence score
    - Recommendation (STRONG_MATCH, GOOD_MATCH, etc.)
    - Match score
    - Feature importance
    - Actionable insights
    """
    try:
        prediction = service.predict_match(
            candidate=request.candidate,
            job_description=request.job_description
        )
        return prediction
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict-and-learn")
def predict_and_learn(request: PredictAndLearnRequest):
    """
    Predict match AND optionally add to training data for continuous learning

    If actual_outcome is provided, the system will:
    1. Make a prediction
    2. Store the record as training data
    3. Automatically retrain if needed

    This enables continuous learning from new hiring decisions.
    """
    try:
        result = service.predict_and_learn(
            candidate=request.candidate,
            job_description=request.job_description,
            actual_outcome=request.actual_outcome,
            notes=request.notes
        )
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Operation failed: {str(e)}"
        )


@app.post("/training-records")
def add_training_record(request: TrainingRecordRequest):
    """
    Add a single historical hiring record for training

    Use this endpoint to add past hiring decisions to train the model.
    The system will automatically retrain when enough new data is added.
    """
    try:
        result = service.add_training_record(
            candidate=request.candidate,
            job_description=request.job_description,
            outcome=request.outcome,
            notes=request.notes
        )
        return {
            "status": "success",
            "message": "Training record added successfully",
            "record_ids": result
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to add training record: {str(e)}"
        )


@app.post("/training-records/bulk")
def add_bulk_training_records(request: BulkTrainingRequest):
    """
    Add multiple historical hiring records at once

    Efficient way to add many training records. The model will
    automatically retrain once after all records are added.
    """
    try:
        records = [
            {
                'candidate': r.candidate,
                'job_description': r.job_description,
                'outcome': r.outcome,
                'notes': r.notes
            }
            for r in request.records
        ]

        result = service.add_bulk_training_data(records)

        return {
            "status": "success",
            "message": f"Added {result['added_count']} out of {result['total_records']} records",
            "details": result
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Bulk insert failed: {str(e)}"
        )


@app.post("/train", response_model=TrainingStatus)
def train_model():
    """
    Manually trigger model training/retraining

    Trains the ML model on all available historical hiring data.
    Typically, the system auto-trains, but this endpoint allows
    manual control.
    """
    try:
        status = service.train_model()
        return status
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training failed: {str(e)}"
        )


@app.get("/status", response_model=TrainingStatus)
def get_status():
    """
    Get current training status of the ML model

    Returns information about:
    - Whether model is trained
    - Number of training records
    - Model accuracy
    - Last training time
    """
    try:
        return service.get_training_status()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get status: {str(e)}"
        )


@app.get("/statistics")
def get_statistics():
    """
    Get comprehensive system statistics

    Returns statistics about:
    - Database (candidates, JDs, records)
    - Model performance
    - Retraining recommendations
    """
    try:
        return service.get_statistics()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get statistics: {str(e)}"
        )


@app.post("/batch-predict")
def batch_predict(request: BatchPredictRequest):
    """
    Predict matches for multiple candidates against one job description

    Returns predictions sorted by success probability (highest first).
    Useful for ranking a pool of candidates for a single position.
    """
    try:
        predictions = service.batch_predict(
            candidates=request.candidates,
            job_description=request.job_description
        )
        return {
            "total_candidates": len(request.candidates),
            "predictions": predictions
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.post("/top-candidates")
def get_top_candidates(request: TopCandidatesRequest):
    """
    Get top N candidates for a job description

    Filters candidates by minimum probability threshold and returns
    the top matches. Ideal for candidate shortlisting.
    """
    try:
        top_candidates = service.get_top_candidates(
            candidates=request.candidates,
            job_description=request.job_description,
            top_n=request.top_n,
            min_probability=request.min_probability
        )
        return {
            "job_description": request.job_description.title,
            "total_evaluated": len(request.candidates),
            "top_n": request.top_n,
            "min_probability": request.min_probability,
            "matched_count": len(top_candidates),
            "top_candidates": top_candidates
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Top candidates selection failed: {str(e)}"
        )


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_trained": service.predictor.is_trained
    }


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
