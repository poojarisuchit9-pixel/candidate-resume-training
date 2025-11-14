"""
Data models for the candidate-JD matching system
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class HiringOutcome(str, Enum):
    """Hiring outcome for a candidate"""
    SELECTED = "selected"
    REJECTED = "rejected"
    PENDING = "pending"


class Candidate(BaseModel):
    """Candidate model with resume/profile information"""
    id: Optional[str] = None
    name: str
    email: str
    resume_text: str = Field(..., description="Full text of the candidate's resume")
    skills: Optional[List[str]] = Field(default_factory=list)
    experience_years: Optional[float] = None
    education: Optional[str] = None
    location: Optional[str] = None
    additional_info: Optional[Dict[str, Any]] = Field(default_factory=dict)
    created_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "name": "John Doe",
                "email": "john.doe@example.com",
                "resume_text": "Experienced Software Engineer with 5 years in Python, ML, and cloud technologies...",
                "skills": ["Python", "Machine Learning", "AWS", "Docker"],
                "experience_years": 5.0,
                "education": "MS Computer Science",
                "location": "San Francisco, CA"
            }
        }


class JobDescription(BaseModel):
    """Job Description model"""
    id: Optional[str] = None
    title: str
    company: Optional[str] = None
    description: str = Field(..., description="Full job description text")
    required_skills: Optional[List[str]] = Field(default_factory=list)
    preferred_skills: Optional[List[str]] = Field(default_factory=list)
    experience_required: Optional[str] = None
    location: Optional[str] = None
    salary_range: Optional[str] = None
    additional_requirements: Optional[Dict[str, Any]] = Field(default_factory=dict)
    created_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "title": "Senior Machine Learning Engineer",
                "company": "Tech Corp",
                "description": "We are looking for an experienced ML engineer to join our AI team...",
                "required_skills": ["Python", "TensorFlow", "Machine Learning"],
                "preferred_skills": ["AWS", "Docker", "Kubernetes"],
                "experience_required": "5+ years",
                "location": "Remote"
            }
        }


class HiringRecord(BaseModel):
    """Record of a hiring decision"""
    id: Optional[str] = None
    candidate_id: str
    jd_id: str
    outcome: HiringOutcome
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    notes: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "candidate_id": "cand_123",
                "jd_id": "jd_456",
                "outcome": "selected",
                "confidence_score": 0.85,
                "notes": "Strong technical skills, good cultural fit"
            }
        }


class PredictionRequest(BaseModel):
    """Request model for predicting candidate success"""
    candidate: Candidate
    job_description: JobDescription

    class Config:
        json_schema_extra = {
            "example": {
                "candidate": Candidate.Config.json_schema_extra["example"],
                "job_description": JobDescription.Config.json_schema_extra["example"]
            }
        }


class PredictionResponse(BaseModel):
    """Response model for prediction"""
    success_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of successful hiring (0-1)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence in prediction")
    recommendation: str = Field(..., description="Hiring recommendation")
    match_score: float = Field(..., ge=0.0, le=1.0, description="Overall match score")
    feature_importance: Dict[str, float] = Field(default_factory=dict)
    insights: List[str] = Field(default_factory=list, description="Key insights about the match")

    class Config:
        json_schema_extra = {
            "example": {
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
                    "Strong skills alignment with 80% required skills match",
                    "Experience level matches requirements",
                    "High semantic similarity between resume and JD"
                ]
            }
        }


class TrainingStatus(BaseModel):
    """Status of the ML model"""
    is_trained: bool
    total_records: int
    selected_count: int
    rejected_count: int
    model_accuracy: Optional[float] = None
    last_trained: Optional[datetime] = None
    feature_names: List[str] = Field(default_factory=list)

    class Config:
        json_schema_extra = {
            "example": {
                "is_trained": True,
                "total_records": 150,
                "selected_count": 45,
                "rejected_count": 105,
                "model_accuracy": 0.87,
                "last_trained": "2025-01-15T10:30:00",
                "feature_names": ["resume_embedding", "jd_embedding", "skills_match", "experience_match"]
            }
        }
