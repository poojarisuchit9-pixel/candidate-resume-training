"""
Feature extraction for candidates and job descriptions
Uses embeddings and statistical features to represent candidates and JDs
"""
import numpy as np
from typing import List, Tuple, Optional
from sentence_transformers import SentenceTransformer
import re
from .models import Candidate, JobDescription


class FeatureExtractor:
    """Extract features from candidates and job descriptions"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize feature extractor
        Args:
            model_name: Name of the sentence transformer model to use
        """
        print(f"Loading embedding model: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

    def extract_candidate_features(self, candidate: Candidate) -> np.ndarray:
        """
        Extract features from a candidate
        Returns a feature vector
        """
        # Text embedding from resume
        resume_embedding = self.embedding_model.encode(
            candidate.resume_text,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Statistical features
        stat_features = []

        # Experience years (normalized to 0-1, assuming max 40 years)
        exp_normalized = min((candidate.experience_years or 0) / 40.0, 1.0)
        stat_features.append(exp_normalized)

        # Number of skills
        num_skills = len(candidate.skills) if candidate.skills else 0
        skills_normalized = min(num_skills / 30.0, 1.0)  # Normalize assuming max 30 skills
        stat_features.append(skills_normalized)

        # Resume length (normalized)
        resume_length = len(candidate.resume_text)
        length_normalized = min(resume_length / 10000.0, 1.0)  # Normalize assuming max 10k chars
        stat_features.append(length_normalized)

        # Has education
        has_education = 1.0 if candidate.education else 0.0
        stat_features.append(has_education)

        # Combine all features
        features = np.concatenate([resume_embedding, stat_features])
        return features

    def extract_jd_features(self, jd: JobDescription) -> np.ndarray:
        """
        Extract features from a job description
        Returns a feature vector
        """
        # Text embedding from JD
        jd_embedding = self.embedding_model.encode(
            jd.description,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        # Statistical features
        stat_features = []

        # Number of required skills
        num_required_skills = len(jd.required_skills) if jd.required_skills else 0
        required_skills_normalized = min(num_required_skills / 20.0, 1.0)
        stat_features.append(required_skills_normalized)

        # Number of preferred skills
        num_preferred_skills = len(jd.preferred_skills) if jd.preferred_skills else 0
        preferred_skills_normalized = min(num_preferred_skills / 20.0, 1.0)
        stat_features.append(preferred_skills_normalized)

        # JD length (normalized)
        jd_length = len(jd.description)
        length_normalized = min(jd_length / 5000.0, 1.0)
        stat_features.append(length_normalized)

        # Has salary range
        has_salary = 1.0 if jd.salary_range else 0.0
        stat_features.append(has_salary)

        # Combine all features
        features = np.concatenate([jd_embedding, stat_features])
        return features

    def calculate_skills_match(
        self,
        candidate_skills: List[str],
        required_skills: List[str],
        preferred_skills: Optional[List[str]] = None
    ) -> Tuple[float, float]:
        """
        Calculate skills match between candidate and JD
        Returns: (required_match_ratio, preferred_match_ratio)
        """
        if not candidate_skills:
            return 0.0, 0.0

        # Normalize skills (lowercase, strip)
        candidate_skills_normalized = {s.lower().strip() for s in candidate_skills}

        # Required skills match
        required_match = 0.0
        if required_skills:
            required_skills_normalized = {s.lower().strip() for s in required_skills}
            matches = candidate_skills_normalized.intersection(required_skills_normalized)
            required_match = len(matches) / len(required_skills_normalized)

        # Preferred skills match
        preferred_match = 0.0
        if preferred_skills:
            preferred_skills_normalized = {s.lower().strip() for s in preferred_skills}
            matches = candidate_skills_normalized.intersection(preferred_skills_normalized)
            preferred_match = len(matches) / len(preferred_skills_normalized)

        return required_match, preferred_match

    def calculate_experience_match(
        self,
        candidate_experience: Optional[float],
        jd_experience_required: Optional[str]
    ) -> float:
        """
        Calculate experience match score
        Returns: match score between 0 and 1
        """
        if not candidate_experience or not jd_experience_required:
            return 0.5  # Neutral score if data is missing

        # Extract years from JD requirement (e.g., "5+ years", "3-5 years")
        matches = re.findall(r'(\d+)', jd_experience_required)
        if not matches:
            return 0.5

        required_years = float(matches[0])  # Take the first number

        # Calculate match score
        if candidate_experience >= required_years:
            # Over-qualified candidates get slightly lower score
            if candidate_experience > required_years * 2:
                return 0.8
            return 1.0
        else:
            # Under-qualified: linear decrease
            return max(0.0, candidate_experience / required_years)

    def extract_match_features(
        self,
        candidate: Candidate,
        jd: JobDescription
    ) -> np.ndarray:
        """
        Extract features that represent the match between candidate and JD
        Returns a combined feature vector
        """
        # Get individual features
        candidate_features = self.extract_candidate_features(candidate)
        jd_features = self.extract_jd_features(jd)

        # Skills match
        required_match, preferred_match = self.calculate_skills_match(
            candidate.skills or [],
            jd.required_skills or [],
            jd.preferred_skills or []
        )

        # Experience match
        experience_match = self.calculate_experience_match(
            candidate.experience_years,
            jd.experience_required
        )

        # Semantic similarity (cosine similarity between embeddings)
        candidate_embedding = candidate_features[:self.embedding_dim]
        jd_embedding = jd_features[:self.embedding_dim]

        cosine_sim = np.dot(candidate_embedding, jd_embedding) / (
            np.linalg.norm(candidate_embedding) * np.linalg.norm(jd_embedding)
        )

        # Location match (simple binary)
        location_match = 0.0
        if candidate.location and jd.location:
            if candidate.location.lower() in jd.location.lower() or \
               jd.location.lower() in candidate.location.lower() or \
               'remote' in jd.location.lower():
                location_match = 1.0

        # Combine all features
        # Concatenate: [candidate_features, jd_features, match_features]
        match_features = np.array([
            required_match,
            preferred_match,
            experience_match,
            cosine_sim,
            location_match
        ])

        combined_features = np.concatenate([
            candidate_features,
            jd_features,
            match_features
        ])

        return combined_features

    def get_feature_names(self) -> List[str]:
        """Get names of all features"""
        names = []

        # Candidate embedding features
        for i in range(self.embedding_dim):
            names.append(f"candidate_emb_{i}")

        # Candidate statistical features
        names.extend([
            "candidate_experience_years",
            "candidate_num_skills",
            "candidate_resume_length",
            "candidate_has_education"
        ])

        # JD embedding features
        for i in range(self.embedding_dim):
            names.append(f"jd_emb_{i}")

        # JD statistical features
        names.extend([
            "jd_num_required_skills",
            "jd_num_preferred_skills",
            "jd_description_length",
            "jd_has_salary"
        ])

        # Match features
        names.extend([
            "required_skills_match",
            "preferred_skills_match",
            "experience_match",
            "semantic_similarity",
            "location_match"
        ])

        return names

    def get_feature_dimension(self) -> int:
        """Get total dimension of feature vector"""
        return (self.embedding_dim + 4) + (self.embedding_dim + 4) + 5
