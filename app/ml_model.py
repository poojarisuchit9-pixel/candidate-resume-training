"""
Machine Learning model for predicting hiring success
"""
import numpy as np
import pickle
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from .models import Candidate, JobDescription, HiringOutcome
from .feature_extractor import FeatureExtractor


class HiringPredictor:
    """ML model for predicting hiring success"""

    def __init__(self, model_path: str = "./models/hiring_model.pkl"):
        """
        Initialize the hiring predictor
        Args:
            model_path: Path to save/load the trained model
        """
        self.model_path = model_path
        self.feature_extractor = FeatureExtractor()
        self.scaler = StandardScaler()
        self.classifier = None
        self.is_trained = False
        self.training_stats = {
            'total_samples': 0,
            'selected_count': 0,
            'rejected_count': 0,
            'accuracy': None,
            'last_trained': None
        }

        # Try to load existing model
        self._load_model()

    def _load_model(self) -> bool:
        """Load model from disk if it exists"""
        model_file = Path(self.model_path)
        if model_file.exists():
            try:
                with open(self.model_path, 'rb') as f:
                    saved_data = pickle.load(f)
                    self.classifier = saved_data['classifier']
                    self.scaler = saved_data['scaler']
                    self.training_stats = saved_data['training_stats']
                    self.is_trained = True
                    print(f"Loaded existing model from {self.model_path}")
                    return True
            except Exception as e:
                print(f"Error loading model: {e}")
                return False
        return False

    def _save_model(self):
        """Save model to disk"""
        model_file = Path(self.model_path)
        model_file.parent.mkdir(parents=True, exist_ok=True)

        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'classifier': self.classifier,
                'scaler': self.scaler,
                'training_stats': self.training_stats
            }, f)
        print(f"Model saved to {self.model_path}")

    def train(
        self,
        training_data: List[Tuple[Candidate, JobDescription, HiringOutcome]],
        auto_select_model: bool = True
    ) -> Dict[str, float]:
        """
        Train the model on historical hiring data
        Args:
            training_data: List of (candidate, jd, outcome) tuples
            auto_select_model: If True, automatically select best model
        Returns:
            Training statistics
        """
        if len(training_data) < 5:
            raise ValueError("Need at least 5 training samples to train the model")

        print(f"Training on {len(training_data)} samples...")

        # Extract features and labels
        X = []
        y = []
        for candidate, jd, outcome in training_data:
            features = self.feature_extractor.extract_match_features(candidate, jd)
            X.append(features)
            y.append(1 if outcome == HiringOutcome.SELECTED else 0)

        X = np.array(X)
        y = np.array(y)

        # Update statistics
        self.training_stats['total_samples'] = len(y)
        self.training_stats['selected_count'] = int(np.sum(y))
        self.training_stats['rejected_count'] = int(len(y) - np.sum(y))

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Select best model if requested
        if auto_select_model and len(training_data) >= 20:
            best_model, best_score = self._select_best_model(X_scaled, y)
            self.classifier = best_model
            self.training_stats['accuracy'] = best_score
        else:
            # Use Random Forest as default
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            )

            # Calibrate for better probability estimates
            self.classifier = CalibratedClassifierCV(self.classifier, cv=min(3, len(training_data) // 2))
            self.classifier.fit(X_scaled, y)

            # Calculate accuracy
            if len(training_data) >= 10:
                scores = cross_val_score(self.classifier, X_scaled, y, cv=min(5, len(training_data) // 2))
                self.training_stats['accuracy'] = float(np.mean(scores))
            else:
                # For small datasets, use simple accuracy
                y_pred = self.classifier.predict(X_scaled)
                self.training_stats['accuracy'] = float(np.mean(y_pred == y))

        self.training_stats['last_trained'] = datetime.now().isoformat()
        self.is_trained = True

        # Save model
        self._save_model()

        print(f"Training completed. Accuracy: {self.training_stats['accuracy']:.3f}")
        return self.training_stats

    def _select_best_model(self, X: np.ndarray, y: np.ndarray) -> Tuple[object, float]:
        """
        Select the best model through cross-validation
        Returns: (best_model, best_score)
        """
        print("Selecting best model...")

        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
        }

        best_score = 0
        best_model = None
        best_name = None

        for name, model in models.items():
            # Calibrate for better probabilities
            calibrated_model = CalibratedClassifierCV(model, cv=min(3, len(X) // 2))
            scores = cross_val_score(calibrated_model, X, y, cv=min(5, len(X) // 2))
            mean_score = np.mean(scores)
            print(f"{name}: {mean_score:.3f}")

            if mean_score > best_score:
                best_score = mean_score
                best_model = calibrated_model
                best_name = name

        print(f"Selected: {best_name} with score {best_score:.3f}")
        best_model.fit(X, y)
        return best_model, best_score

    def predict(
        self,
        candidate: Candidate,
        jd: JobDescription
    ) -> Dict[str, any]:
        """
        Predict hiring success probability for a candidate-JD pair
        Returns: Dictionary with prediction results
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Please train the model first or add training data.")

        # Extract features
        features = self.feature_extractor.extract_match_features(candidate, jd)
        X = features.reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        # Get prediction and probability
        prediction = self.classifier.predict(X_scaled)[0]
        probabilities = self.classifier.predict_proba(X_scaled)[0]

        # Probability of success (class 1)
        success_probability = float(probabilities[1])

        # Calculate match metrics
        required_match, preferred_match = self.feature_extractor.calculate_skills_match(
            candidate.skills or [],
            jd.required_skills or [],
            jd.preferred_skills or []
        )

        experience_match = self.feature_extractor.calculate_experience_match(
            candidate.experience_years,
            jd.experience_required
        )

        # Get semantic similarity from features (it's the second to last feature)
        semantic_similarity = float(features[-2])

        # Calculate overall match score (weighted average)
        match_score = (
            required_match * 0.35 +
            preferred_match * 0.15 +
            experience_match * 0.25 +
            semantic_similarity * 0.25
        )

        # Determine recommendation
        if success_probability >= 0.75:
            recommendation = "STRONG_MATCH"
        elif success_probability >= 0.60:
            recommendation = "GOOD_MATCH"
        elif success_probability >= 0.40:
            recommendation = "MODERATE_MATCH"
        else:
            recommendation = "WEAK_MATCH"

        # Generate insights
        insights = self._generate_insights(
            required_match,
            preferred_match,
            experience_match,
            semantic_similarity,
            candidate,
            jd
        )

        # Feature importance (simplified)
        feature_importance = {
            'skills_match': float(required_match * 0.35),
            'experience_match': float(experience_match * 0.25),
            'semantic_similarity': float(semantic_similarity * 0.25),
            'preferred_skills_match': float(preferred_match * 0.15)
        }

        # Confidence is based on how far the probability is from 0.5 (uncertain)
        confidence = float(abs(success_probability - 0.5) * 2)

        return {
            'success_probability': success_probability,
            'confidence': confidence,
            'recommendation': recommendation,
            'match_score': match_score,
            'feature_importance': feature_importance,
            'insights': insights
        }

    def _generate_insights(
        self,
        required_match: float,
        preferred_match: float,
        experience_match: float,
        semantic_similarity: float,
        candidate: Candidate,
        jd: JobDescription
    ) -> List[str]:
        """Generate human-readable insights about the match"""
        insights = []

        # Skills insights
        if required_match >= 0.8:
            insights.append(f"Excellent skills alignment with {int(required_match * 100)}% required skills match")
        elif required_match >= 0.6:
            insights.append(f"Good skills match with {int(required_match * 100)}% of required skills")
        elif required_match < 0.4:
            insights.append(f"Limited skills match ({int(required_match * 100)}% of required skills)")

        # Experience insights
        if experience_match >= 0.9:
            insights.append("Experience level perfectly matches requirements")
        elif experience_match >= 0.7:
            insights.append("Experience level aligns well with requirements")
        elif experience_match < 0.5:
            insights.append("Experience level below requirements")

        # Semantic similarity
        if semantic_similarity >= 0.7:
            insights.append("High semantic similarity between resume and job description")
        elif semantic_similarity < 0.4:
            insights.append("Resume content differs significantly from job requirements")

        # Preferred skills
        if preferred_match >= 0.6:
            insights.append(f"Strong match on preferred skills ({int(preferred_match * 100)}%)")

        # Add count-based insights
        if candidate.skills and jd.required_skills:
            matched_skills = set(s.lower() for s in candidate.skills).intersection(
                set(s.lower() for s in jd.required_skills)
            )
            if len(matched_skills) > 0:
                insights.append(f"Matches {len(matched_skills)} out of {len(jd.required_skills)} required skills")

        return insights

    def get_training_stats(self) -> Dict:
        """Get current training statistics"""
        return {
            'is_trained': self.is_trained,
            'total_records': self.training_stats['total_samples'],
            'selected_count': self.training_stats['selected_count'],
            'rejected_count': self.training_stats['rejected_count'],
            'model_accuracy': self.training_stats['accuracy'],
            'last_trained': self.training_stats['last_trained'],
            'feature_names': self.feature_extractor.get_feature_names()
        }

    def needs_retraining(self, new_samples_count: int = 0) -> bool:
        """
        Determine if model needs retraining
        Args:
            new_samples_count: Number of new samples since last training
        Returns:
            True if retraining is recommended
        """
        if not self.is_trained:
            return True

        # Retrain if we have significant new data (>10% growth or >20 new samples)
        if new_samples_count > 20:
            return True

        if self.training_stats['total_samples'] > 0:
            growth_ratio = new_samples_count / self.training_stats['total_samples']
            if growth_ratio > 0.1:
                return True

        return False
