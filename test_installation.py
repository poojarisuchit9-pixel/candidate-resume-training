"""
Test script to verify the installation and basic functionality
Run this to ensure everything is set up correctly
"""
import sys


def check_imports():
    """Check if all required packages are installed"""
    print("Checking required packages...")

    required_packages = [
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("pydantic", "Pydantic"),
        ("sentence_transformers", "Sentence Transformers"),
        ("sklearn", "Scikit-learn"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("sqlalchemy", "SQLAlchemy"),
    ]

    missing_packages = []

    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT FOUND")
            missing_packages.append(name)

    if missing_packages:
        print(f"\n✗ Missing packages: {', '.join(missing_packages)}")
        print("  Run: pip install -r requirements.txt")
        return False

    print("\n✓ All required packages installed!")
    return True


def check_modules():
    """Check if application modules can be imported"""
    print("\nChecking application modules...")

    modules = [
        ("app.models", "Data Models"),
        ("app.database", "Database Layer"),
        ("app.feature_extractor", "Feature Extractor"),
        ("app.ml_model", "ML Model"),
        ("app.service", "Service Layer"),
        ("app.main", "FastAPI Application"),
    ]

    for module_name, description in modules:
        try:
            __import__(module_name)
            print(f"  ✓ {description}")
        except Exception as e:
            print(f"  ✗ {description} - ERROR: {str(e)}")
            return False

    print("\n✓ All application modules OK!")
    return True


def test_basic_functionality():
    """Test basic functionality"""
    print("\nTesting basic functionality...")

    try:
        from app.models import Candidate, JobDescription, HiringOutcome
        from app.database import Database
        from app.feature_extractor import FeatureExtractor
        import tempfile
        import os

        # Test 1: Create data models
        print("  Testing data models...")
        candidate = Candidate(
            name="Test User",
            email="test@example.com",
            resume_text="Test resume text",
            skills=["Python"],
            experience_years=5.0
        )
        jd = JobDescription(
            title="Test Job",
            description="Test job description",
            required_skills=["Python"]
        )
        print("    ✓ Data models work")

        # Test 2: Test database
        print("  Testing database...")
        temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        temp_db.close()

        db = Database(temp_db.name)
        cand_id = db.add_candidate(candidate)
        jd_id = db.add_job_description(jd)

        retrieved_cand = db.get_candidate(cand_id)
        assert retrieved_cand.name == candidate.name

        os.unlink(temp_db.name)
        print("    ✓ Database works")

        # Test 3: Test feature extraction
        print("  Testing feature extraction...")
        extractor = FeatureExtractor()
        features = extractor.extract_match_features(candidate, jd)
        assert len(features) > 0
        print("    ✓ Feature extraction works")

        print("\n✓ Basic functionality tests passed!")
        return True

    except Exception as e:
        print(f"\n✗ Functionality test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 80)
    print("  INSTALLATION TEST")
    print("=" * 80)
    print()

    all_ok = True

    if not check_imports():
        all_ok = False

    if not check_modules():
        all_ok = False

    if not test_basic_functionality():
        all_ok = False

    print("\n" + "=" * 80)

    if all_ok:
        print("  ✓ INSTALLATION SUCCESSFUL!")
        print("=" * 80)
        print("\nNext steps:")
        print("  1. Start the API server: python run_server.py")
        print("  2. Run the example: python examples/example_usage.py")
        print("  3. Visit http://localhost:8000/docs for API documentation")
        return 0
    else:
        print("  ✗ INSTALLATION ISSUES DETECTED")
        print("=" * 80)
        print("\nPlease fix the issues above and run this test again.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
