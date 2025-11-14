"""
Main service for candidate-JD matching system
Coordinates database, ML model, and predictions
"""
from typing import Dict, List, Optional
from .database import Database
from .ml_model import HiringPredictor
from .models import (
    Candidate,
    JobDescription,
    HiringRecord,
    HiringOutcome,
    PredictionResponse,
    TrainingStatus
)


class CandidateMatchingService:
    """Main service orchestrating the candidate-JD matching system"""

    def __init__(
        self,
        db_path: str = "./data/hiring_data.db",
        model_path: str = "./models/hiring_model.pkl"
    ):
        """
        Initialize the matching service
        Args:
            db_path: Path to SQLite database
            model_path: Path to ML model file
        """
        self.db = Database(db_path)
        self.predictor = HiringPredictor(model_path)
        self._samples_since_training = 0

    def add_training_record(
        self,
        candidate: Candidate,
        job_description: JobDescription,
        outcome: HiringOutcome,
        notes: Optional[str] = None,
        auto_retrain: bool = True
    ) -> Dict[str, str]:
        """
        Add a new training record (historical hiring decision)
        Args:
            candidate: Candidate information
            job_description: Job description
            outcome: Hiring outcome (selected/rejected)
            notes: Optional notes about the decision
            auto_retrain: If True, automatically retrain when needed
        Returns:
            Dictionary with IDs of created records
        """
        # Add candidate to database
        candidate_id = self.db.add_candidate(candidate)

        # Add job description to database
        jd_id = self.db.add_job_description(job_description)

        # Create hiring record
        hiring_record = HiringRecord(
            candidate_id=candidate_id,
            jd_id=jd_id,
            outcome=outcome,
            notes=notes
        )
        record_id = self.db.add_hiring_record(hiring_record)

        # Track new samples
        if outcome in [HiringOutcome.SELECTED, HiringOutcome.REJECTED]:
            self._samples_since_training += 1

        # Auto-retrain if needed
        if auto_retrain and self.predictor.needs_retraining(self._samples_since_training):
            print("Auto-retraining model with new data...")
            self.train_model()
            self._samples_since_training = 0

        return {
            'candidate_id': candidate_id,
            'jd_id': jd_id,
            'record_id': record_id
        }

    def add_bulk_training_data(
        self,
        records: List[Dict],
        auto_retrain: bool = True
    ) -> Dict[str, int]:
        """
        Add multiple training records at once
        Args:
            records: List of dicts with 'candidate', 'job_description', and 'outcome'
            auto_retrain: If True, automatically retrain after adding all records
        Returns:
            Summary of records added
        """
        added_count = 0
        for record in records:
            try:
                self.add_training_record(
                    candidate=record['candidate'],
                    job_description=record['job_description'],
                    outcome=record['outcome'],
                    notes=record.get('notes'),
                    auto_retrain=False  # Don't retrain for each record
                )
                added_count += 1
            except Exception as e:
                print(f"Error adding record: {e}")

        # Retrain once after all records are added
        if auto_retrain and added_count > 0:
            print(f"Added {added_count} records. Retraining model...")
            self.train_model()
            self._samples_since_training = 0

        return {
            'total_records': len(records),
            'added_count': added_count,
            'failed_count': len(records) - added_count
        }

    def train_model(self) -> TrainingStatus:
        """
        Train or retrain the ML model with all available data
        Returns:
            Training status
        """
        # Get all training data from database
        training_data = self.db.get_all_training_data()

        if len(training_data) < 5:
            return TrainingStatus(
                is_trained=False,
                total_records=len(training_data),
                selected_count=sum(1 for _, _, outcome in training_data if outcome == HiringOutcome.SELECTED),
                rejected_count=sum(1 for _, _, outcome in training_data if outcome == HiringOutcome.REJECTED),
                model_accuracy=None,
                last_trained=None,
                feature_names=[]
            )

        # Train the model
        stats = self.predictor.train(training_data)

        # Get full status
        return self.get_training_status()

    def predict_match(
        self,
        candidate: Candidate,
        job_description: JobDescription
    ) -> PredictionResponse:
        """
        Predict the success probability of a candidate-JD match
        Args:
            candidate: Candidate to evaluate
            job_description: Job description to match against
        Returns:
            Prediction response with probability and insights
        """
        # Get prediction from ML model
        prediction = self.predictor.predict(candidate, job_description)

        return PredictionResponse(
            success_probability=prediction['success_probability'],
            confidence=prediction['confidence'],
            recommendation=prediction['recommendation'],
            match_score=prediction['match_score'],
            feature_importance=prediction['feature_importance'],
            insights=prediction['insights']
        )

    def predict_and_learn(
        self,
        candidate: Candidate,
        job_description: JobDescription,
        actual_outcome: Optional[HiringOutcome] = None,
        notes: Optional[str] = None
    ) -> Dict:
        """
        Predict match AND optionally add to training data for continuous learning
        Args:
            candidate: Candidate to evaluate
            job_description: Job description to match against
            actual_outcome: If provided, add this as training data
            notes: Optional notes about the decision
        Returns:
            Dictionary with prediction and training record IDs (if applicable)
        """
        # Get prediction
        prediction = self.predict_match(candidate, job_description)

        result = {
            'prediction': prediction.model_dump()
        }

        # If actual outcome is provided, add to training data
        if actual_outcome:
            record_ids = self.add_training_record(
                candidate=candidate,
                job_description=job_description,
                outcome=actual_outcome,
                notes=notes
            )
            result['training_record'] = record_ids
            result['continuous_learning'] = True
        else:
            result['continuous_learning'] = False

        return result

    def get_training_status(self) -> TrainingStatus:
        """
        Get current training status of the model
        Returns:
            Training status information
        """
        stats = self.predictor.get_training_stats()
        return TrainingStatus(**stats)

    def get_statistics(self) -> Dict:
        """
        Get overall system statistics
        Returns:
            Statistics about the system
        """
        db_stats = self.db.get_statistics()
        training_stats = self.predictor.get_training_stats()

        return {
            'database': db_stats,
            'model': training_stats,
            'samples_since_training': self._samples_since_training,
            'needs_retraining': self.predictor.needs_retraining(self._samples_since_training)
        }

    def batch_predict(
        self,
        candidates: List[Candidate],
        job_description: JobDescription
    ) -> List[Dict]:
        """
        Predict matches for multiple candidates against one JD
        Args:
            candidates: List of candidates
            job_description: Job description to match against
        Returns:
            List of predictions, sorted by success probability (descending)
        """
        predictions = []

        for candidate in candidates:
            try:
                prediction = self.predict_match(candidate, job_description)
                predictions.append({
                    'candidate': candidate.model_dump(),
                    'prediction': prediction.model_dump()
                })
            except Exception as e:
                print(f"Error predicting for candidate {candidate.name}: {e}")

        # Sort by success probability (highest first)
        predictions.sort(
            key=lambda x: x['prediction']['success_probability'],
            reverse=True
        )

        return predictions

    def get_top_candidates(
        self,
        candidates: List[Candidate],
        job_description: JobDescription,
        top_n: int = 10,
        min_probability: float = 0.5
    ) -> List[Dict]:
        """
        Get top N candidates for a job description
        Args:
            candidates: List of candidates to evaluate
            job_description: Job description
            top_n: Number of top candidates to return
            min_probability: Minimum success probability threshold
        Returns:
            List of top candidates with predictions
        """
        # Get all predictions
        all_predictions = self.batch_predict(candidates, job_description)

        # Filter by minimum probability
        filtered = [
            p for p in all_predictions
            if p['prediction']['success_probability'] >= min_probability
        ]

        # Return top N
        return filtered[:top_n]
