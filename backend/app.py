import os
import re
import uuid
import io

import mysql.connector
from flask import Flask, request, jsonify, session, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from PyPDF2 import PdfReader
from docx import Document
from PIL import Image
from sentence_transformers import SentenceTransformer, util


# Environment and Flask configuration
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")
if not app.secret_key:
    raise RuntimeError("SECRET_KEY is missing from your .env file.")

DATA_DIR = os.getenv("DATA_DIR", ".")
UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")
PROFILE_FOLDER = os.path.join(DATA_DIR, "profile_uploads")
IS_PRODUCTION = os.getenv("FLASK_ENV_MODE", "development") == "production"
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:5000").rstrip("/")
ALLOWED_EXTENSIONS = {"pdf", "docx"}

app.config.update(
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    PROFILE_FOLDER=PROFILE_FOLDER,
    MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="None" if IS_PRODUCTION else "Lax",
    SESSION_COOKIE_SECURE=IS_PRODUCTION
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROFILE_FOLDER, exist_ok=True)

ALLOWED_ORIGINS = ["http://localhost:5173", "http://localhost:5174"]
for _o in os.getenv("FRONTEND_URL", "").split(","):
    _o = _o.strip().rstrip("/")
    if _o:
        ALLOWED_ORIGINS.append(_o)

CORS(
    app,
    origins=ALLOWED_ORIGINS,
    supports_credentials=True
)


# Semantic matching model (loaded lazily)
semantic_model = None
SEMANTIC_SKILL_THRESHOLD = 0.50
SEMANTIC_LOW = 0.20
SEMANTIC_HIGH = 0.70
SKILL_WEIGHT = 0.60
SEMANTIC_WEIGHT = 0.40
MAX_CHUNKS = 300


def get_semantic_model():
    global semantic_model
    if semantic_model is None:
        semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
    return semantic_model


def split_into_chunks(text):
    parts = re.split(r"[\n\r\u2022]+|(?<=[.!?])\s+", text)
    chunks = [part.strip() for part in parts if len(part.strip()) >= 15]
    if not chunks and text.strip():
        chunks = [text.strip()[:1000]]
    return chunks[:MAX_CHUNKS]


def normalize_similarity(raw_similarity):
    score = (
        (raw_similarity - SEMANTIC_LOW) /
        (SEMANTIC_HIGH - SEMANTIC_LOW)
    )
    return round(max(0.0, min(1.0, score)) * 100)


def semantic_analysis(resume_text, job_description, missing_skills):
    """Compare resume/JD text and score each missing skill separately."""
    model = get_semantic_model()
    resume_chunks = split_into_chunks(resume_text)
    jd_chunks = split_into_chunks(job_description)

    if not resume_chunks or not jd_chunks:
        return 0, [], []

    resume_embeddings = model.encode(
        resume_chunks,
        convert_to_tensor=True,
        normalize_embeddings=True
    )
    jd_embeddings = model.encode(
        jd_chunks,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    similarity_matrix = util.cos_sim(jd_embeddings, resume_embeddings)
    best_per_jd_chunk = similarity_matrix.max(dim=1).values
    raw_score = float(best_per_jd_chunk.mean().item())
    semantic_score = normalize_similarity(raw_score)

    semantic_matches = []
    semantic_skill_analysis = []

    if missing_skills:
        skill_prompts = [
            f"Practical experience, knowledge, or projects involving {skill}."
            for skill in missing_skills
        ]
        skill_embeddings = model.encode(
            skill_prompts,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        skill_similarities = util.cos_sim(
            skill_embeddings,
            resume_embeddings
        )
        best_per_skill = skill_similarities.max(dim=1).values

        for index, skill in enumerate(missing_skills):
            similarity = float(best_per_skill[index].item())
            similarity_percentage = round(
                max(0.0, min(1.0, similarity)) * 100
            )
            is_match = similarity >= SEMANTIC_SKILL_THRESHOLD

            item = {
                "skill": skill,
                "similarity": round(similarity, 3),
                "similarityPercentage": similarity_percentage,
                "status": "Matched" if is_match else "Not matched"
            }
            semantic_skill_analysis.append(item)

            # Keep the existing semanticMatches response compatible:
            # it contains only skills that pass the matching threshold.
            if is_match:
                semantic_matches.append({
                    "skill": skill,
                    "similarity": round(similarity, 2)
                })

    return semantic_score, semantic_matches, semantic_skill_analysis


# Database
def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST") or os.getenv("MYSQLHOST") or "localhost",
        port=int(os.getenv("DB_PORT") or os.getenv("MYSQLPORT") or 3306),
        user=os.getenv("DB_USER") or os.getenv("MYSQLUSER") or "resume_app",
        password=os.getenv("DB_PASSWORD") or os.getenv("MYSQLPASSWORD"),
        database=os.getenv("DB_NAME") or os.getenv("MYSQLDATABASE") or "resume_analyzer"
    )


def create_users_table():
    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(100) NOT NULL,
                email VARCHAR(150) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("SHOW COLUMNS FROM users LIKE 'profile_photo'")
        if not cursor.fetchone():
            cursor.execute("""
                ALTER TABLE users
                ADD COLUMN profile_photo VARCHAR(255) NULL
            """)
        connection.commit()
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/db-test", methods=["GET"])
def db_test():
    connection = None
    try:
        connection = get_db_connection()
        return jsonify({
            "message": "MySQL Database Connected Successfully!",
            "status": "success"
        }), 200
    except Exception:
        app.logger.exception("Database connection failed")
        return jsonify({
            "error": "Database connection failed. Check MySQL settings."
        }), 500
    finally:
        if connection and connection.is_connected():
            connection.close()


# Registration and login
@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid request data"}), 400

    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not name or not email or not password:
        return jsonify({"error": "All fields are required"}), 400
    if len(password) < 8:
        return jsonify({
            "error": "Password must be at least 8 characters"
        }), 400

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
        if cursor.fetchone():
            return jsonify({"error": "Email already registered"}), 409

        hashed_password = generate_password_hash(password)
        cursor.execute("""
            INSERT INTO users (name, email, password)
            VALUES (%s, %s, %s)
        """, (name, email, hashed_password))
        connection.commit()
        return jsonify({
            "message": "Registration successful!",
            "status": "success"
        }), 201
    except Exception:
        app.logger.exception("Registration failed")
        return jsonify({"error": "Registration failed"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid request data"}), 400

    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not email or not password:
        return jsonify({
            "error": "Email and password are required"
        }), 400

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()

        if not user or not check_password_hash(user["password"], password):
            return jsonify({"error": "Invalid email or password"}), 401

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]

        return jsonify({
            "message": "Login successful!",
            "status": "success",
            "user": {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"]
            }
        }), 200
    except Exception:
        app.logger.exception("Login failed")
        return jsonify({"error": "Login failed"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/me", methods=["GET"])
def current_user():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, name, email, profile_photo FROM users WHERE id = %s",
            (session["user_id"],)
        )
        user = cursor.fetchone()
        if not user:
            return jsonify({"error": "User not found"}), 404

        photo_url = None
        if user["profile_photo"]:
            photo_url = (
                f"{BACKEND_URL}/profile-photos/"
                f"{user['profile_photo']}"
            )

        return jsonify({
            "status": "success",
            "user": {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"],
                "profile_photo": photo_url
            }
        }), 200
    except Exception:
        app.logger.exception("Could not fetch user profile")
        return jsonify({"error": "Could not load profile"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({
        "message": "Logout successful!",
        "status": "success"
    }), 200


# Profile management
@app.route("/update-profile", methods=["PUT"])
def update_profile():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid request data"}), 400

    name = data.get("name", "").strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400
    if len(name) > 100:
        return jsonify({
            "error": "Name cannot exceed 100 characters"
        }), 400

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE users SET name = %s WHERE id = %s",
            (name, session["user_id"])
        )
        connection.commit()
        session["user_name"] = name
        return jsonify({
            "message": "Profile updated successfully!",
            "status": "success",
            "user": {
                "id": session["user_id"],
                "name": name,
                "email": session.get("user_email")
            }
        }), 200
    except Exception:
        app.logger.exception("Profile update failed")
        return jsonify({"error": "Could not update profile"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/change-password", methods=["PUT"])
def change_password():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid request data"}), 400

    current_password = data.get("current_password", "")
    new_password = data.get("new_password", "")
    if not current_password or not new_password:
        return jsonify({"error": "All fields are required"}), 400
    if len(new_password) < 8:
        return jsonify({
            "error": "New password must be at least 8 characters"
        }), 400

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT password FROM users WHERE id = %s",
            (session["user_id"],)
        )
        user = cursor.fetchone()
        if not user:
            return jsonify({"error": "User not found"}), 404
        if not check_password_hash(user["password"], current_password):
            return jsonify({
                "error": "Current password is incorrect"
            }), 401

        hashed_password = generate_password_hash(new_password)
        cursor.execute(
            "UPDATE users SET password = %s WHERE id = %s",
            (hashed_password, session["user_id"])
        )
        connection.commit()
        return jsonify({
            "message": "Password changed successfully!",
            "status": "success"
        }), 200
    except Exception:
        app.logger.exception("Password change failed")
        return jsonify({"error": "Password change failed"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/upload-profile-photo", methods=["POST"])
def upload_profile_photo():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401
    if "photo" not in request.files:
        return jsonify({"error": "No photo selected"}), 400

    photo = request.files["photo"]
    if photo.filename == "":
        return jsonify({"error": "No photo selected"}), 400

    image_data = photo.read()
    if len(image_data) > 2 * 1024 * 1024:
        return jsonify({"error": "Photo must be under 2 MB"}), 400

    connection = None
    cursor = None
    filepath = None
    try:
        image = Image.open(io.BytesIO(image_data))
        if image.format not in ("JPEG", "PNG", "WEBP"):
            return jsonify({
                "error": "Only JPG, PNG and WEBP images are allowed"
            }), 400
        image.verify()

        extension = {
            "JPEG": "jpg",
            "PNG": "png",
            "WEBP": "webp"
        }[image.format]
        filename = f"{uuid.uuid4()}.{extension}"
        filepath = os.path.join(PROFILE_FOLDER, filename)

        image = Image.open(io.BytesIO(image_data))
        image.save(filepath)

        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT profile_photo FROM users WHERE id = %s",
            (session["user_id"],)
        )
        user = cursor.fetchone()

        cursor.execute(
            "UPDATE users SET profile_photo = %s WHERE id = %s",
            (filename, session["user_id"])
        )
        connection.commit()

        if user and user["profile_photo"]:
            old_path = os.path.join(PROFILE_FOLDER, user["profile_photo"])
            if os.path.exists(old_path):
                os.remove(old_path)

        return jsonify({
            "message": "Profile photo uploaded successfully!",
            "status": "success",
            "photo_url": (
                f"{BACKEND_URL}/profile-photos/{filename}"
            )
        }), 200
    except Exception:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        app.logger.exception("Profile photo upload failed")
        return jsonify({"error": "Could not upload profile photo"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


@app.route("/profile-photos/<filename>", methods=["GET"])
def get_profile_photo(filename):
    return send_from_directory(PROFILE_FOLDER, filename)


@app.route("/remove-profile-photo", methods=["DELETE"])
def remove_profile_photo():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401

    connection = None
    cursor = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(
            "SELECT profile_photo FROM users WHERE id = %s",
            (session["user_id"],)
        )
        user = cursor.fetchone()

        if user and user["profile_photo"]:
            old_path = os.path.join(PROFILE_FOLDER, user["profile_photo"])
            if os.path.exists(old_path):
                os.remove(old_path)

        cursor.execute(
            "UPDATE users SET profile_photo = NULL WHERE id = %s",
            (session["user_id"],)
        )
        connection.commit()
        return jsonify({
            "message": "Profile photo removed successfully!",
            "status": "success"
        }), 200
    except Exception:
        app.logger.exception("Profile photo removal failed")
        return jsonify({"error": "Could not remove profile photo"}), 500
    finally:
        if cursor:
            cursor.close()
        if connection and connection.is_connected():
            connection.close()


# Resume parsing and skill matching
def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def extract_pdf_text(filepath):
    reader = PdfReader(filepath)
    extracted = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted.append(page_text)
    return "\n".join(extracted)


def extract_docx_text(filepath):
    document = Document(filepath)
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


SKILLS = [
    "Python", "Java", "C++", "C#", "C", "JavaScript", "TypeScript",
    "React", "Angular", "Vue", "HTML", "CSS", "Flask", "Django",
    "Node.js", "Express", "SQL", "MySQL", "PostgreSQL", "MongoDB",
    "REST API", "Git", "GitHub", "Docker", "AWS", "Machine Learning",
    "Deep Learning", "NLP", "Data Analysis", "Pandas", "NumPy",
    "TensorFlow", "PyTorch", "Excel", "Communication",
    "Problem Solving", "Teamwork"
]

SKILL_ALIASES = {
    "JavaScript": ["JS", "ECMAScript", "ES6"],
    "React": ["React.js", "ReactJS"],
    "Vue": ["Vue.js", "VueJS"],
    "Node.js": ["NodeJS", "Node js"],
    "Express": ["Express.js", "ExpressJS"],
    "PostgreSQL": ["Postgres"],
    "REST API": ["RESTful", "RESTful API", "REST APIs", "RESTful APIs"],
    "Machine Learning": ["ML"],
    "NLP": ["Natural Language Processing"],
    "AWS": ["Amazon Web Services"],
    "C#": ["C Sharp", "CSharp"],
    "Data Analysis": ["Data Analytics"],
    "Problem Solving": ["Problem-Solving"],
    "Teamwork": ["Team Work", "Team Player"],
    "TensorFlow": ["Tensor Flow"],
    "PyTorch": ["Torch"]
}


def find_skills(text):
    found = []
    text = text.lower()

    for skill in SKILLS:
        aliases = SKILL_ALIASES.get(skill, [])
        for name in [skill] + aliases:
            pattern = (
                r"(?<![a-z0-9])" +
                re.escape(name.lower()) +
                r"(?![a-z0-9])"
            )
            if re.search(pattern, text):
                found.append(skill)
                break
    return found


def calculate_section_scores(resume_text, required_skills, resume_skills):
    text = resume_text.lower()
    lines = [line.strip().lower() for line in resume_text.splitlines() if line.strip()]

    def has(pattern):
        return bool(re.search(pattern, text, re.IGNORECASE))

    def has_heading(pattern):
        return any(
            re.match(pattern, line, re.IGNORECASE)
            for line in lines
        )

    def calculate_score(checks):
        return round(sum(
            weight for condition, weight in checks if condition
        ))

    # Skills Score
    required = set(required_skills or [])
    available = set(resume_skills or [])

    skills_score = (
        round(len(required & available) / len(required) * 100)
        if required else 0
    )

    # Education Score
    education_score = calculate_score([
        (has_heading(r"^(education|academic background|educational qualifications)\b"), 15),
        (has(r"\b(bachelor|b\.?sc|master|m\.?sc|phd|diploma|degree)\b"), 25),
        (has(r"\b(university|college|institute|school)\b"), 20),
        (has(r"\b(computer science|engineering|business|science|arts|commerce)\b"), 15),
        (has(r"\b(19|20)\d{2}\b"), 10),
        (has(r"\b(gpa|cgpa|grade|honors|honours|coursework)\b"), 15)
    ])

    # Experience Score
    experience_score = calculate_score([
        (has_heading(r"^(experience|work experience|employment history|professional experience)\b"), 15),
        (has(r"\b(developer|engineer|manager|intern|designer|analyst|assistant|officer)\b"), 20),
        (has(r"\b(company|organization|organisation|employer|inc\.?|ltd\.?)\b"), 15),
        (has(r"\b(19|20)\d{2}\b|\b(months?|years?)\b"), 15),
        (has(r"\b(developed|managed|created|designed|implemented|maintained|led|built|tested)\b"), 20),
        (has(r"\b(increased|reduced|improved|achieved|delivered|successfully|%|percent)\b"), 15)
    ])

    # Projects Score
    projects_score = calculate_score([
        (has_heading(r"^(projects|personal projects|academic projects|project experience|portfolio)\b"), 15),
        (has(r"\b(project|application|website|system|platform)\b"), 15),
        (has(r"\b(developed|built|created|designed|implemented)\b"), 20),
        (has(r"\b(html|css|javascript|react|python|java|mysql|mongodb|node\.?js)\b"), 15),
        (has(r"\b(technologies|tools|frameworks|database|libraries)\b"), 15),
        (has(r"\b(features|functionality|responsive|authentication|dashboard|integration)\b"), 10),
        (has(r"\b(deployed|users|performance|result|improved|completed)\b"), 10)
    ])

    return {
        "skills": skills_score,
        "education": education_score,
        "experience": experience_score,
        "projects": projects_score
    }

# Resume analysis API
@app.route("/analyze", methods=["POST"])
def analyze_resume():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401
    if "resume" not in request.files:
        return jsonify({"error": "No resume file uploaded"}), 400

    resume_file = request.files["resume"]
    job_description = request.form.get("job_description", "").strip()

    if resume_file.filename == "":
        return jsonify({"error": "Please select a resume file"}), 400
    if not job_description:
        return jsonify({"error": "Please enter a job description"}), 400
    if not allowed_file(resume_file.filename):
        return jsonify({
            "error": "Only PDF and DOCX files are allowed"
        }), 400

    original_filename = secure_filename(resume_file.filename)
    extension = original_filename.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}.{extension}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        resume_file.save(filepath)

        if extension == "pdf":
            resume_text = extract_pdf_text(filepath)
        else:
            resume_text = extract_docx_text(filepath)

        if not resume_text.strip():
            return jsonify({
                "error": "Could not extract readable text from this resume"
            }), 400

        required_skills = find_skills(job_description)
        resume_skills = find_skills(resume_text)

        keyword_found = [
            skill for skill in required_skills if skill in resume_skills
        ]
        keyword_missing = [
            skill for skill in required_skills if skill not in resume_skills
        ]

        # If the embedding model is unavailable, keyword analysis still works.
        semantic_available = True
        try:
            (
                semantic_score,
                semantic_matches,
                semantic_skill_analysis
            ) = semantic_analysis(
                resume_text,
                job_description,
                keyword_missing
            )
        except Exception:
            app.logger.exception("Semantic matching failed; using keywords")
            semantic_score = None
            semantic_matches = []
            semantic_skill_analysis = []
            semantic_available = False

        semantic_skill_names = [
            item["skill"] for item in semantic_matches
        ]

        found_skills = keyword_found + semantic_skill_names
        missing_skills = [
            skill for skill in keyword_missing
            if skill not in semantic_skill_names
        ]

        if required_skills:
            skill_score = round(
                len(keyword_found) / len(required_skills) * 100
            )
            if semantic_available:
                partial_skill_score = round(
                    (
                        len(keyword_found) +
                        0.5 * len(semantic_skill_names)
                    ) / len(required_skills) * 100
                )
                match_percentage = round(
                    SKILL_WEIGHT * partial_skill_score +
                    SEMANTIC_WEIGHT * semantic_score
                )
            else:
                match_percentage = skill_score
        else:
            skill_score = 0
            match_percentage = semantic_score if semantic_available else 0

        match_percentage = max(0, min(100, match_percentage))
        section_scores = calculate_section_scores(
    resume_text,
    required_skills,
    resume_skills
)

        suggestions = []
        for skill in missing_skills:
            suggestions.append(
                f"Consider adding relevant experience or projects "
                f"demonstrating {skill}, if you have that experience."
            )

        for item in semantic_matches:
            suggestions.append(
                f"Your resume has content related to {item['skill']}, "
                f"but the exact keyword is missing. Mention "
                f"'{item['skill']}' explicitly if it accurately describes "
                f"your experience, so ATS systems can detect it."
            )

        if not required_skills:
            suggestions.append(
                "No supported skills were detected in the job description. "
                "Try providing a more detailed job description."
            )

        if semantic_available and semantic_score < 40:
            suggestions.append(
                "Your resume content is not closely related to the job "
                "description. Tailor your summary, projects and experience "
                "to this role."
            )

        return jsonify({
            "message": "Resume analyzed successfully",
            "filename": original_filename,
            "requiredSkills": required_skills,
            "foundSkills": found_skills,
            "missingSkills": missing_skills,
            "semanticMatches": semantic_matches,
            "semanticSkillAnalysis": semantic_skill_analysis,
            "semanticMatchedSkills": [
                item["skill"] for item in semantic_matches
            ],
            "semanticUnmatchedSkills": [
                item["skill"] for item in semantic_skill_analysis
                if item["status"] == "Not matched"
            ],
            "skillMatchPercentage": skill_score,
            "sectionScores": {
            "skills": skill_score,
           "education": section_scores["education"],
           "experience": section_scores["experience"],
           "projects": section_scores["projects"]
            },
            "semanticScore": semantic_score,
            "matchPercentage": match_percentage,
            "matchingMethod": (
                "keyword_and_semantic"
                if semantic_available else "keyword_fallback"
            ),
            "suggestions": suggestions
        }), 200

    except Exception:
        app.logger.exception("Resume analysis failed")
        return jsonify({
            "error": "Resume analysis failed. Please check the file and try again."
        }), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


# Resume upload API
@app.route("/upload", methods=["POST"])
def upload_resume():
    if "user_id" not in session:
        return jsonify({"error": "Please login first"}), 401
    if "resume" not in request.files:
        return jsonify({"error": "No resume file uploaded"}), 400

    resume_file = request.files["resume"]
    if resume_file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(resume_file.filename):
        return jsonify({
            "error": "Only PDF and DOCX files are allowed"
        }), 400

    filename = secure_filename(resume_file.filename)
    extension = filename.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}.{extension}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        resume_file.save(filepath)
        if extension == "pdf":
            text = extract_pdf_text(filepath)
        else:
            text = extract_docx_text(filepath)

        return jsonify({
            "message": "Resume uploaded successfully",
            "filename": filename,
            "text": text
        }), 200
    except Exception:
        app.logger.exception("Resume extraction failed")
        return jsonify({"error": "Could not extract resume text"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/rewrite-bullet", methods=["POST"])
def rewrite_bullet():
    try:
        data = request.get_json()

        text = data.get("text", "").strip()

        if not text:
            return jsonify({
                "error": "Please enter a resume bullet point."
            }), 400

        if len(text) > 1000:
            return jsonify({
                "error": "Text must be under 1000 characters."
            }), 400

        replacements = {
            "i am responsible for developing": "Managed",
            "responsible for": "Managed",
            "worked on": "Contributed to",
            "helped with": "Assisted in",
            "helped": "Supported",
            "made": "Created",
            "did": "Completed",
            "used": "Utilized"
        }

        rewritten = text.strip()

        for old, new in replacements.items():
            if rewritten.lower().startswith(old):
                rewritten = new + rewritten[len(old):]
                break

        rewritten = rewritten[0].upper() + rewritten[1:]

        if rewritten[-1] not in ".!?":
            rewritten += "."

        return jsonify({
            "success": True,
            "originalText": text,
            "rewrittenText": rewritten
        })

    except Exception as e:
        app.logger.exception("Bullet point rewriting failed")
        return jsonify({
            "error": "Unable to rewrite the bullet point."
        }), 500

try:
    create_users_table()
    print("Users table is ready!")
except Exception:
    app.logger.exception("Database initialization failed")


@app.route("/", methods=["GET"])
def home():
    return "Resume Analyzer Backend is Running!"


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
