"""
Database layer for storing candidates, JDs, and hiring records
"""
import sqlite3
import json
import uuid
from datetime import datetime
from typing import List, Optional, Tuple
from pathlib import Path
from .models import Candidate, JobDescription, HiringRecord, HiringOutcome


class Database:
    """SQLite database for hiring data"""

    def __init__(self, db_path: str = "./data/hiring_data.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize database schema"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Candidates table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS candidates (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                resume_text TEXT NOT NULL,
                skills TEXT,
                experience_years REAL,
                education TEXT,
                location TEXT,
                additional_info TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Job descriptions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS job_descriptions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT,
                description TEXT NOT NULL,
                required_skills TEXT,
                preferred_skills TEXT,
                experience_required TEXT,
                location TEXT,
                salary_range TEXT,
                additional_requirements TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Hiring records table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS hiring_records (
                id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                jd_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                confidence_score REAL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (candidate_id) REFERENCES candidates(id),
                FOREIGN KEY (jd_id) REFERENCES job_descriptions(id)
            )
        """)

        conn.commit()
        conn.close()

    def add_candidate(self, candidate: Candidate) -> str:
        """Add a candidate to the database"""
        if not candidate.id:
            candidate.id = f"cand_{uuid.uuid4().hex[:12]}"

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO candidates
            (id, name, email, resume_text, skills, experience_years, education, location, additional_info)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            candidate.id,
            candidate.name,
            candidate.email,
            candidate.resume_text,
            json.dumps(candidate.skills) if candidate.skills else None,
            candidate.experience_years,
            candidate.education,
            candidate.location,
            json.dumps(candidate.additional_info) if candidate.additional_info else None
        ))

        conn.commit()
        conn.close()
        return candidate.id

    def add_job_description(self, jd: JobDescription) -> str:
        """Add a job description to the database"""
        if not jd.id:
            jd.id = f"jd_{uuid.uuid4().hex[:12]}"

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO job_descriptions
            (id, title, company, description, required_skills, preferred_skills,
             experience_required, location, salary_range, additional_requirements)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            jd.id,
            jd.title,
            jd.company,
            jd.description,
            json.dumps(jd.required_skills) if jd.required_skills else None,
            json.dumps(jd.preferred_skills) if jd.preferred_skills else None,
            jd.experience_required,
            jd.location,
            jd.salary_range,
            json.dumps(jd.additional_requirements) if jd.additional_requirements else None
        ))

        conn.commit()
        conn.close()
        return jd.id

    def add_hiring_record(self, record: HiringRecord) -> str:
        """Add a hiring record to the database"""
        if not record.id:
            record.id = f"hr_{uuid.uuid4().hex[:12]}"

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO hiring_records
            (id, candidate_id, jd_id, outcome, confidence_score, notes)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record.id,
            record.candidate_id,
            record.jd_id,
            record.outcome.value,
            record.confidence_score,
            record.notes
        ))

        conn.commit()
        conn.close()
        return record.id

    def get_candidate(self, candidate_id: str) -> Optional[Candidate]:
        """Get a candidate by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return Candidate(
            id=row['id'],
            name=row['name'],
            email=row['email'],
            resume_text=row['resume_text'],
            skills=json.loads(row['skills']) if row['skills'] else [],
            experience_years=row['experience_years'],
            education=row['education'],
            location=row['location'],
            additional_info=json.loads(row['additional_info']) if row['additional_info'] else {}
        )

    def get_job_description(self, jd_id: str) -> Optional[JobDescription]:
        """Get a job description by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM job_descriptions WHERE id = ?", (jd_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return JobDescription(
            id=row['id'],
            title=row['title'],
            company=row['company'],
            description=row['description'],
            required_skills=json.loads(row['required_skills']) if row['required_skills'] else [],
            preferred_skills=json.loads(row['preferred_skills']) if row['preferred_skills'] else [],
            experience_required=row['experience_required'],
            location=row['location'],
            salary_range=row['salary_range'],
            additional_requirements=json.loads(row['additional_requirements']) if row['additional_requirements'] else {}
        )

    def get_all_training_data(self) -> List[Tuple[Candidate, JobDescription, HiringOutcome]]:
        """Get all training data (candidates, JDs, and outcomes)"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                c.*,
                j.*,
                hr.outcome,
                hr.id as hr_id
            FROM hiring_records hr
            JOIN candidates c ON hr.candidate_id = c.id
            JOIN job_descriptions j ON hr.jd_id = j.id
            WHERE hr.outcome IN ('selected', 'rejected')
        """)

        rows = cursor.fetchall()
        conn.close()

        training_data = []
        for row in rows:
            candidate = Candidate(
                id=row['id'],
                name=row['name'],
                email=row['email'],
                resume_text=row['resume_text'],
                skills=json.loads(row['skills']) if row['skills'] else [],
                experience_years=row['experience_years'],
                education=row['education'],
                location=row['location'],
                additional_info=json.loads(row['additional_info']) if row['additional_info'] else {}
            )

            jd = JobDescription(
                id=row[10],  # jd.id is at position 10 after candidate fields
                title=row[11],
                company=row[12],
                description=row[13],
                required_skills=json.loads(row[14]) if row[14] else [],
                preferred_skills=json.loads(row[15]) if row[15] else [],
                experience_required=row[16],
                location=row[17],
                salary_range=row[18],
                additional_requirements=json.loads(row[19]) if row[19] else {}
            )

            outcome = HiringOutcome(row['outcome'])
            training_data.append((candidate, jd, outcome))

        return training_data

    def get_statistics(self) -> dict:
        """Get database statistics"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) as count FROM candidates")
        total_candidates = cursor.fetchone()['count']

        cursor.execute("SELECT COUNT(*) as count FROM job_descriptions")
        total_jds = cursor.fetchone()['count']

        cursor.execute("SELECT COUNT(*) as count FROM hiring_records")
        total_records = cursor.fetchone()['count']

        cursor.execute("SELECT COUNT(*) as count FROM hiring_records WHERE outcome = 'selected'")
        selected_count = cursor.fetchone()['count']

        cursor.execute("SELECT COUNT(*) as count FROM hiring_records WHERE outcome = 'rejected'")
        rejected_count = cursor.fetchone()['count']

        conn.close()

        return {
            'total_candidates': total_candidates,
            'total_job_descriptions': total_jds,
            'total_records': total_records,
            'selected_count': selected_count,
            'rejected_count': rejected_count
        }
