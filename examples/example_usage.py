"""
Example usage of the Candidate-JD Matching System
Demonstrates the complete workflow from training to prediction
"""
import requests
import json
from typing import List, Dict

# API Configuration
API_URL = "http://localhost:8000"


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def add_sample_training_data():
    """Add sample historical hiring data"""
    print_section("Adding Sample Training Data")

    # Sample training records
    training_records = [
        {
            "candidate": {
                "name": "Alice Johnson",
                "email": "alice@example.com",
                "resume_text": "Senior Machine Learning Engineer with 6 years of experience. Expert in Python, TensorFlow, PyTorch, and deep learning. Built and deployed multiple ML models in production. Strong background in computer vision and NLP. MS in Computer Science from Stanford.",
                "skills": ["Python", "TensorFlow", "PyTorch", "Machine Learning", "Deep Learning", "AWS", "Docker"],
                "experience_years": 6.0,
                "education": "MS Computer Science, Stanford University"
            },
            "job_description": {
                "title": "Senior Machine Learning Engineer",
                "company": "Tech Corp",
                "description": "We are looking for an experienced ML engineer to join our AI team. You will work on cutting-edge ML projects, build and deploy models, and collaborate with cross-functional teams. Strong Python and deep learning experience required.",
                "required_skills": ["Python", "Machine Learning", "TensorFlow", "Deep Learning"],
                "preferred_skills": ["AWS", "Docker", "Kubernetes"],
                "experience_required": "5+ years"
            },
            "outcome": "selected",
            "notes": "Strong technical skills, excellent culture fit"
        },
        {
            "candidate": {
                "name": "Bob Smith",
                "email": "bob@example.com",
                "resume_text": "Junior developer with 2 years of experience. Worked on web applications using React and Node.js. Some exposure to Python. Looking to transition into ML.",
                "skills": ["JavaScript", "React", "Node.js", "Python"],
                "experience_years": 2.0,
                "education": "BS Computer Science"
            },
            "job_description": {
                "title": "Senior Machine Learning Engineer",
                "company": "Tech Corp",
                "description": "We are looking for an experienced ML engineer to join our AI team. You will work on cutting-edge ML projects, build and deploy models, and collaborate with cross-functional teams. Strong Python and deep learning experience required.",
                "required_skills": ["Python", "Machine Learning", "TensorFlow", "Deep Learning"],
                "preferred_skills": ["AWS", "Docker", "Kubernetes"],
                "experience_required": "5+ years"
            },
            "outcome": "rejected",
            "notes": "Insufficient ML experience, doesn't meet experience requirements"
        },
        {
            "candidate": {
                "name": "Carol White",
                "email": "carol@example.com",
                "resume_text": "Full-stack engineer with 5 years of experience in Python, Django, React, and PostgreSQL. Built scalable web applications serving millions of users. Experience with AWS and CI/CD. Strong problem-solving skills.",
                "skills": ["Python", "Django", "React", "PostgreSQL", "AWS", "Docker"],
                "experience_years": 5.0,
                "education": "BS Computer Science"
            },
            "job_description": {
                "title": "Senior Backend Engineer",
                "company": "StartupXYZ",
                "description": "Join our backend team to build scalable APIs and services. We use Python, Django, PostgreSQL, and AWS. You'll design systems, write clean code, and mentor junior developers.",
                "required_skills": ["Python", "Django", "SQL", "REST APIs"],
                "preferred_skills": ["AWS", "Docker", "Redis"],
                "experience_required": "4+ years"
            },
            "outcome": "selected",
            "notes": "Perfect match for backend role"
        },
        {
            "candidate": {
                "name": "David Lee",
                "email": "david@example.com",
                "resume_text": "Data Scientist with 7 years of experience. Expert in statistical analysis, Python, R, SQL, and data visualization. Built predictive models for business problems. Strong communication skills.",
                "skills": ["Python", "R", "SQL", "Statistics", "Machine Learning", "Pandas", "Scikit-learn"],
                "experience_years": 7.0,
                "education": "PhD Statistics"
            },
            "job_description": {
                "title": "Senior Data Scientist",
                "company": "Analytics Inc",
                "description": "Looking for a data scientist to analyze complex datasets, build predictive models, and communicate insights to stakeholders. Strong statistics and Python required.",
                "required_skills": ["Python", "Statistics", "Machine Learning", "SQL"],
                "preferred_skills": ["R", "Tableau", "Business acumen"],
                "experience_required": "5+ years"
            },
            "outcome": "selected",
            "notes": "Excellent statistical background, strong communicator"
        },
        {
            "candidate": {
                "name": "Emma Davis",
                "email": "emma@example.com",
                "resume_text": "Frontend developer with 3 years of experience in React, JavaScript, HTML, CSS. Built responsive UIs and worked with design teams. Some backend exposure with Node.js.",
                "skills": ["React", "JavaScript", "HTML", "CSS", "Node.js"],
                "experience_years": 3.0,
                "education": "BS Computer Science"
            },
            "job_description": {
                "title": "Senior Backend Engineer",
                "company": "StartupXYZ",
                "description": "Join our backend team to build scalable APIs and services. We use Python, Django, PostgreSQL, and AWS. You'll design systems, write clean code, and mentor junior developers.",
                "required_skills": ["Python", "Django", "SQL", "REST APIs"],
                "preferred_skills": ["AWS", "Docker", "Redis"],
                "experience_required": "4+ years"
            },
            "outcome": "rejected",
            "notes": "Frontend focused, lacks backend Python experience"
        },
        {
            "candidate": {
                "name": "Frank Wilson",
                "email": "frank@example.com",
                "resume_text": "ML Engineer with 4 years of experience in Python, scikit-learn, and traditional ML. Worked on recommendation systems and fraud detection. Experience with AWS deployment.",
                "skills": ["Python", "Scikit-learn", "Machine Learning", "AWS", "Pandas", "SQL"],
                "experience_years": 4.0,
                "education": "MS Computer Science"
            },
            "job_description": {
                "title": "Senior Machine Learning Engineer",
                "company": "Tech Corp",
                "description": "We are looking for an experienced ML engineer to join our AI team. You will work on cutting-edge ML projects, build and deploy models, and collaborate with cross-functional teams. Strong Python and deep learning experience required.",
                "required_skills": ["Python", "Machine Learning", "TensorFlow", "Deep Learning"],
                "preferred_skills": ["AWS", "Docker", "Kubernetes"],
                "experience_required": "5+ years"
            },
            "outcome": "rejected",
            "notes": "Good ML background but lacks deep learning experience, slightly below experience requirement"
        }
    ]

    # Add records in bulk
    response = requests.post(
        f"{API_URL}/training-records/bulk",
        json={"records": training_records}
    )

    if response.status_code == 200:
        result = response.json()
        print(f"✓ Successfully added {result['details']['added_count']} training records")
        print(f"  Failed: {result['details']['failed_count']}")
    else:
        print(f"✗ Error adding training data: {response.text}")

    return response.status_code == 200


def check_model_status():
    """Check if model is trained and get statistics"""
    print_section("Model Status")

    response = requests.get(f"{API_URL}/status")

    if response.status_code == 200:
        status = response.json()
        print(f"Model Trained: {status['is_trained']}")
        print(f"Total Records: {status['total_records']}")
        print(f"Selected: {status['selected_count']}")
        print(f"Rejected: {status['rejected_count']}")

        if status['model_accuracy']:
            print(f"Accuracy: {status['model_accuracy']:.2%}")

        if status['last_trained']:
            print(f"Last Trained: {status['last_trained']}")

        return status['is_trained']
    else:
        print(f"✗ Error getting status: {response.text}")
        return False


def train_model():
    """Manually train the model"""
    print_section("Training Model")

    response = requests.post(f"{API_URL}/train")

    if response.status_code == 200:
        status = response.json()
        print(f"✓ Model trained successfully!")
        print(f"  Accuracy: {status['model_accuracy']:.2%}")
        print(f"  Training samples: {status['total_records']}")
    else:
        print(f"✗ Training failed: {response.text}")


def predict_single_candidate():
    """Predict for a single candidate"""
    print_section("Single Candidate Prediction")

    # New candidate to evaluate
    candidate = {
        "name": "Grace Chen",
        "email": "grace@example.com",
        "resume_text": "Machine Learning Engineer with 5 years of experience. Strong background in Python, TensorFlow, and PyTorch. Built recommendation systems and NLP models. Deployed ML models to production using AWS. Experience with MLOps and model monitoring.",
        "skills": ["Python", "TensorFlow", "PyTorch", "Machine Learning", "NLP", "AWS"],
        "experience_years": 5.0,
        "education": "MS Computer Science"
    }

    job_description = {
        "title": "Senior Machine Learning Engineer",
        "company": "Tech Corp",
        "description": "We are looking for an experienced ML engineer to join our AI team. You will work on cutting-edge ML projects, build and deploy models, and collaborate with cross-functional teams. Strong Python and deep learning experience required.",
        "required_skills": ["Python", "Machine Learning", "TensorFlow", "Deep Learning"],
        "preferred_skills": ["AWS", "Docker", "Kubernetes"],
        "experience_required": "5+ years"
    }

    response = requests.post(
        f"{API_URL}/predict",
        json={
            "candidate": candidate,
            "job_description": job_description
        }
    )

    if response.status_code == 200:
        prediction = response.json()

        print(f"Candidate: {candidate['name']}")
        print(f"Position: {job_description['title']}\n")

        print(f"Success Probability: {prediction['success_probability']:.1%}")
        print(f"Confidence: {prediction['confidence']:.1%}")
        print(f"Recommendation: {prediction['recommendation']}")
        print(f"Overall Match Score: {prediction['match_score']:.1%}\n")

        print("Feature Importance:")
        for feature, importance in prediction['feature_importance'].items():
            print(f"  {feature}: {importance:.2f}")

        print("\nInsights:")
        for insight in prediction['insights']:
            print(f"  • {insight}")

    else:
        print(f"✗ Prediction failed: {response.text}")


def batch_predict_candidates():
    """Predict for multiple candidates"""
    print_section("Batch Candidate Evaluation")

    # Multiple candidates to evaluate
    candidates = [
        {
            "name": "Henry Park",
            "email": "henry@example.com",
            "resume_text": "Senior ML Engineer with 7 years of experience in deep learning, computer vision, and NLP. Expert in TensorFlow and PyTorch.",
            "skills": ["Python", "TensorFlow", "PyTorch", "Deep Learning", "Computer Vision", "NLP"],
            "experience_years": 7.0,
            "education": "MS Computer Science"
        },
        {
            "name": "Iris Martinez",
            "email": "iris@example.com",
            "resume_text": "Data Engineer with 4 years of experience. Strong Python and SQL skills. Built data pipelines using Airflow. Some ML exposure.",
            "skills": ["Python", "SQL", "Airflow", "Spark", "AWS"],
            "experience_years": 4.0,
            "education": "BS Computer Science"
        },
        {
            "name": "Jack Brown",
            "email": "jack@example.com",
            "resume_text": "ML Engineer with 6 years in traditional ML and deep learning. Extensive experience with scikit-learn, TensorFlow, and model deployment.",
            "skills": ["Python", "TensorFlow", "Scikit-learn", "Machine Learning", "Deep Learning", "Docker"],
            "experience_years": 6.0,
            "education": "PhD Machine Learning"
        }
    ]

    job_description = {
        "title": "Senior Machine Learning Engineer",
        "company": "Tech Corp",
        "description": "We are looking for an experienced ML engineer to join our AI team. Strong Python and deep learning experience required.",
        "required_skills": ["Python", "Machine Learning", "TensorFlow", "Deep Learning"],
        "preferred_skills": ["AWS", "Docker", "Kubernetes"],
        "experience_required": "5+ years"
    }

    response = requests.post(
        f"{API_URL}/batch-predict",
        json={
            "candidates": candidates,
            "job_description": job_description
        }
    )

    if response.status_code == 200:
        result = response.json()

        print(f"Position: {job_description['title']}")
        print(f"Total Candidates Evaluated: {result['total_candidates']}\n")

        print("Ranking (by success probability):\n")

        for i, pred in enumerate(result['predictions'], 1):
            candidate = pred['candidate']
            prediction = pred['prediction']

            print(f"{i}. {candidate['name']}")
            print(f"   Success Probability: {prediction['success_probability']:.1%}")
            print(f"   Recommendation: {prediction['recommendation']}")
            print(f"   Top Insight: {prediction['insights'][0] if prediction['insights'] else 'N/A'}")
            print()

    else:
        print(f"✗ Batch prediction failed: {response.text}")


def demonstrate_continuous_learning():
    """Demonstrate continuous learning workflow"""
    print_section("Continuous Learning Demo")

    # New candidate
    candidate = {
        "name": "Karen Taylor",
        "email": "karen@example.com",
        "resume_text": "Full-stack engineer with 5 years of Python and React experience. Built web applications with Django and PostgreSQL.",
        "skills": ["Python", "Django", "React", "PostgreSQL", "AWS"],
        "experience_years": 5.0,
        "education": "BS Computer Science"
    }

    job_description = {
        "title": "Senior Backend Engineer",
        "company": "StartupXYZ",
        "description": "Join our backend team to build scalable APIs and services using Python and Django.",
        "required_skills": ["Python", "Django", "SQL", "REST APIs"],
        "preferred_skills": ["AWS", "Docker", "Redis"],
        "experience_required": "4+ years"
    }

    # Step 1: Make prediction
    print("Step 1: Making prediction for candidate...")

    response = requests.post(
        f"{API_URL}/predict",
        json={
            "candidate": candidate,
            "job_description": job_description
        }
    )

    if response.status_code == 200:
        prediction = response.json()
        print(f"  Prediction: {prediction['success_probability']:.1%} success probability")
        print(f"  Recommendation: {prediction['recommendation']}")

    # Step 2: After hiring decision, add to training data
    print("\nStep 2: After interview, candidate was selected. Adding to training data...")

    response = requests.post(
        f"{API_URL}/predict-and-learn",
        json={
            "candidate": candidate,
            "job_description": job_description,
            "actual_outcome": "selected",
            "notes": "Great culture fit, strong technical skills"
        }
    )

    if response.status_code == 200:
        result = response.json()
        print(f"  ✓ Added to training data")
        print(f"  Continuous Learning: {result['continuous_learning']}")
        print(f"  Model will auto-retrain when sufficient new data is available")

    # Step 3: Check updated statistics
    print("\nStep 3: Checking updated statistics...")

    response = requests.get(f"{API_URL}/statistics")

    if response.status_code == 200:
        stats = response.json()
        print(f"  Total training records: {stats['database']['total_records']}")
        print(f"  Needs retraining: {stats['needs_retraining']}")


def main():
    """Run all examples"""
    print("\n" + "=" * 80)
    print("  CANDIDATE-JD MATCHING SYSTEM - EXAMPLE USAGE")
    print("=" * 80)

    # Check if API is running
    try:
        requests.get(f"{API_URL}/health", timeout=5)
    except requests.exceptions.ConnectionError:
        print(f"\n✗ Error: Cannot connect to API at {API_URL}")
        print("  Please start the API server first:")
        print("  python -m uvicorn app.main:app --reload")
        return

    # Workflow
    print("\n1. Adding sample training data...")
    if not add_sample_training_data():
        return

    print("\n2. Checking model status...")
    if not check_model_status():
        print("\n3. Model not trained, training now...")
        train_model()

    print("\n4. Making single candidate prediction...")
    predict_single_candidate()

    print("\n5. Evaluating multiple candidates (batch)...")
    batch_predict_candidates()

    print("\n6. Demonstrating continuous learning...")
    demonstrate_continuous_learning()

    print("\n" + "=" * 80)
    print("  DEMO COMPLETE!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Visit http://localhost:8000/docs for interactive API documentation")
    print("  2. Add your own training data")
    print("  3. Integrate with your hiring workflow")
    print()


if __name__ == "__main__":
    main()
