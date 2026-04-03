import json
import os
import re
import hashlib
from datetime import datetime
from uuid import uuid4

import pdfplumber
from docx import Document
from flask import Flask, flash, redirect, render_template, request, session, url_for
from google import genai
from google.genai import types
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

UPLOAD_FOLDER = "uploads"
DATA_DIR = "data"
USERS_FILE = os.path.join(DATA_DIR, "users.json")
CACHE_FILE = os.path.join(DATA_DIR, "analysis_cache.json")
MAX_RESUME_CHARS = int(os.getenv("MAX_RESUME_CHARS", "3000"))
MAX_JD_CHARS = int(os.getenv("MAX_JD_CHARS", "2200"))
ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", "gemini-2.5-flash")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

api_key = os.getenv(
    "GEMINI_API_KEY",
    os.getenv("GOOGLE_API_KEY", ""),
)
client = genai.Client(api_key=api_key) if api_key else None


def _load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def _get_current_user():
    email = session.get("user_email")
    if not email:
        return None
    users = _load_users()
    return users.get(email)


def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def _extract_json_payload(content):
    if not content:
        return ""

    cleaned = content.strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        if len(parts) > 1:
            cleaned = parts[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start:end + 1]
    return cleaned


def extract_text(filepath):
    text = ""
    try:
        if filepath.lower().endswith(".pdf"):
            with pdfplumber.open(filepath) as pdf:
                text = " ".join(page.extract_text() or "" for page in pdf.pages)
        elif filepath.lower().endswith(".docx"):
            doc = Document(filepath)
            text = " ".join(p.text for p in doc.paragraphs)
    except Exception as e:
        print("Extraction Error:", e)
    return text[:MAX_RESUME_CHARS]


def _extract_experience_years(resume_text):
    patterns = [
        r"(\d{1,2})\s*\+?\s*(?:years|year|yrs|yr)\b",
        r"experience\s*(?:of|:)?\s*(\d{1,2})\s*\+?\s*(?:years|year|yrs|yr)",
    ]
    years_found = []
    for pat in patterns:
        for match in re.findall(pat, resume_text.lower()):
            try:
                years_found.append(int(match))
            except ValueError:
                pass
    if not years_found:
        return None
    return max(years_found)


def _estimate_salary(resume_text, role):
    text = resume_text.lower()
    role_text = (role or "").lower()

    years = _extract_experience_years(text)
    if years is None:
        base = 70000
    elif years <= 1:
        base = 55000
    elif years <= 3:
        base = 75000
    elif years <= 6:
        base = 100000
    elif years <= 10:
        base = 130000
    else:
        base = 160000

    skill_weights = {
        "python": 8000,
        "java": 7000,
        "javascript": 6000,
        "react": 9000,
        "node": 9000,
        "sql": 7000,
        "aws": 12000,
        "azure": 10000,
        "docker": 8000,
        "kubernetes": 10000,
        "machine learning": 15000,
        "data analysis": 10000,
    }

    detected_skills = [skill for skill in skill_weights if skill in text]
    bonus = sum(skill_weights[s] for s in detected_skills)
    bonus = min(bonus, 60000)

    role_multiplier = 1.0
    if any(x in role_text for x in ["machine learning", "ai", "data scientist"]):
        role_multiplier = 1.12
    elif any(x in role_text for x in ["devops", "cloud", "platform"]):
        role_multiplier = 1.10
    elif any(x in role_text for x in ["backend", "full stack", "full-stack"]):
        role_multiplier = 1.05
    elif any(x in role_text for x in ["frontend", "front-end"]):
        role_multiplier = 0.98

    median = int((base + bonus) * role_multiplier)
    low = int(round((median * 0.85) / 1000) * 1000)
    high = int(round((median * 1.15) / 1000) * 1000)

    signal_count = len(detected_skills) + (1 if years is not None else 0)
    if signal_count >= 6:
        confidence = "High"
    elif signal_count >= 3:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "currency": "USD",
        "low": low,
        "high": high,
        "median": median,
        "confidence": confidence,
        "experience_years": years,
        "detected_skills": detected_skills[:8],
        "note": "Estimated annual base salary range for US market based on resume signals.",
    }


def _format_timestamp(iso_string):
    if not iso_string:
        return "Just now"
    try:
        return datetime.fromisoformat(iso_string).strftime("%b %d, %Y")
    except ValueError:
        return iso_string


def _serialize_history(history):
    items = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        entry = dict(item)
        entry["display_time"] = _format_timestamp(item.get("timestamp"))
        items.append(entry)
    return items


def _build_dashboard_insights(data, role, history):
    found_skills = data.get("found_skills") or []
    missing_skills = data.get("missing_skills") or []
    interview_prep = data.get("interview_prep") or []
    roadmap = data.get("roadmap") or {}
    match_score = int(data.get("match_score") or 0)
    previous_score = None

    for item in history or []:
        prev = item.get("match_score")
        if isinstance(prev, int):
            previous_score = prev
            break

    score_delta = None if previous_score is None else match_score - previous_score
    if score_delta is None:
        trend_text = "Baseline report created"
    elif score_delta > 0:
        trend_text = f"Up {score_delta}% from your last saved analysis"
    elif score_delta < 0:
        trend_text = f"Down {abs(score_delta)}% compared with your last saved analysis"
    else:
        trend_text = "Matching your previous analysis score"

    strengths = found_skills[:3] or ["Role alignment", "Transferable experience", "Resume structure"]
    focus_skills = missing_skills[:3] or ["Tailored achievements", "Keyword coverage", "Project impact"]
    readiness = "Interview-ready" if match_score >= 80 else "Close to ready" if match_score >= 65 else "Needs targeted improvements"

    priority_actions = [
        {
            "title": "Close the biggest gaps",
            "detail": f"Add proof of {', '.join(focus_skills)} in projects, impact bullets, or certifications.",
            "icon": "fa-layer-group",
        },
        {
            "title": "Sharpen ATS language",
            "detail": data.get("ats_optimization") or "Mirror the job description language in a more natural, results-driven way.",
            "icon": "fa-file-circle-check",
        },
        {
            "title": "Prepare for interviews",
            "detail": interview_prep[0].get("question") if interview_prep else "Practice explaining your most relevant project with metrics and tradeoffs.",
            "icon": "fa-comments",
        },
    ]

    return {
        "headline": f"{data.get('match_level', 'Candidate Match')} for {role}",
        "readiness": readiness,
        "trend_text": trend_text,
        "strengths": strengths,
        "focus_skills": focus_skills,
        "priority_actions": priority_actions,
        "profile_score": min(100, max(45, match_score + len(found_skills) * 2 - len(missing_skills))),
        "history_count": len(history or []),
        "roadmap_preview": roadmap.get("day_30") or "Build momentum with one clear improvement this month.",
    }


def analyze_with_ai(resume_text, role, jd):
    if not client:
        return None, "Missing API key. Set GEMINI_API_KEY in your environment and restart the app."

    jd = (jd or "")[:MAX_JD_CHARS]
    fingerprint_raw = f"{resume_text}|{role}|{jd}"
    cache_key = hashlib.sha256(fingerprint_raw.encode("utf-8")).hexdigest()
    cache = _load_cache()
    cached_item = cache.get(cache_key)
    if cached_item and isinstance(cached_item, dict):
        return cached_item, None

    prompt = f"""
You are an HR recruiter and career coach.
Analyze the resume for role: {role}.
Return only valid JSON with keys:
match_score, match_level, found_skills, missing_skills, ats_optimization, interview_prep, yt_videos, roadmap.
Rules:
- match_score integer 0-100
- match_level in ["Strong Match","Moderate Match","Weak Match"]
- interview_prep exactly 5 objects with keys question, reason
- yt_videos exactly 3 objects with keys title, query
- roadmap object with keys day_30, day_60, day_90
- no markdown, no extra text

Resume:
{resume_text}

Job Description:
{jd}

Target Role: {role}

"""

    content = ""
    try:
        response = client.models.generate_content(
            model=ANALYSIS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )

        content = (response.text or "").strip()
        data = json.loads(_extract_json_payload(content))
        cache[cache_key] = data
        # Keep cache bounded so file size doesn't grow forever.
        if len(cache) > 200:
            oldest_keys = list(cache.keys())[:50]
            for key in oldest_keys:
                cache.pop(key, None)
        _save_cache(cache)
        return data, None

    except json.JSONDecodeError as e:
        print("JSON PARSE ERROR:", e)
        print("RAW AI RESPONSE:", content)
        return None, "AI response parsing failed. Please try again."

    except Exception as e:
        print("AI ERROR:", e)
        return None, f"AI analysis failed: {str(e)}"


@app.route("/register", methods=["POST"])
def register():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not name or not email or not password:
        flash("Please fill all registration fields.", "error")
        return redirect(url_for("index"))

    users = _load_users()
    if email in users:
        flash("Email already registered. Please log in.", "error")
        return redirect(url_for("index"))

    users[email] = {
        "name": name,
        "email": email,
        "password_hash": generate_password_hash(password, method="pbkdf2:sha256"),
        "created_at": datetime.utcnow().isoformat(),
        "last_login": None,
        "analysis_history": [],
    }
    _save_users(users)
    flash("Registration successful. Please log in.", "success")
    return redirect(url_for("index"))


@app.route("/login", methods=["POST"])
def login():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    users = _load_users()
    user = users.get(email)
    if not user or not check_password_hash(user.get("password_hash", ""), password):
        flash("Invalid email or password.", "error")
        return redirect(url_for("index"))

    user["last_login"] = datetime.utcnow().isoformat()
    users[email] = user
    _save_users(users)

    session["user_email"] = email
    flash(f"Welcome back, {user['name']}!", "success")
    return redirect(url_for("index"))


@app.route("/logout", methods=["POST"])
def logout():
    session.pop("user_email", None)
    flash("Logged out successfully.", "success")
    return redirect(url_for("index"))


@app.route("/", methods=["GET", "POST"])
def index():
    user = _get_current_user()
    history = _serialize_history((user.get("analysis_history") or [])[:5]) if user else []
    if request.method == "POST":
        if not user:
            flash("Please log in to analyze resumes.", "error")
            return redirect(url_for("index"))

        file = request.files.get("resume")
        role = request.form.get("role", "").strip()
        jd = request.form.get("jd", "").strip()

        if not (file and role and jd):
            return render_template(
                "index.html",
                analyzed=False,
                error="Please fill in all fields and upload a resume.",
                user=user,
                history=history,
            )

        filename = secure_filename(file.filename)
        if not filename.lower().endswith((".pdf", ".docx")):
            return render_template(
                "index.html",
                analyzed=False,
                error="Only PDF and DOCX files are supported.",
                user=user,
                history=history,
            )

        safe_name = f"{uuid4().hex}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, safe_name)
        file.save(filepath)
        resume_text = extract_text(filepath)

        if not resume_text.strip():
            return render_template(
                "index.html",
                analyzed=False,
                error="Could not extract text from your resume. Please check the file.",
                user=user,
                history=history,
            )

        data, ai_error = analyze_with_ai(resume_text, role, jd)
        if data is None:
            return render_template(
                "index.html",
                analyzed=False,
                error=ai_error or "AI analysis failed.",
                user=user,
                history=history,
            )

        salary = _estimate_salary(resume_text, role)
        data["salary_estimate"] = salary

        users = _load_users()
        db_user = users.get(user["email"], user)
        history = db_user.get("analysis_history", [])
        history.insert(
            0,
            {
                "timestamp": datetime.utcnow().isoformat(),
                "role": role,
                "match_score": data.get("match_score"),
                "salary_range": f"${salary['low']:,} - ${salary['high']:,}",
            },
        )
        db_user["analysis_history"] = history[:10]
        users[user["email"]] = db_user
        _save_users(users)
        display_history = _serialize_history(db_user.get("analysis_history", [])[:5])
        dashboard_insights = _build_dashboard_insights(data, role, db_user.get("analysis_history", [])[1:])

        return render_template(
            "index.html",
            analyzed=True,
            data=data,
            role=role,
            user=db_user,
            history=display_history,
            dashboard_insights=dashboard_insights,
        )

    return render_template(
        "index.html",
        analyzed=False,
        user=user,
        history=history,
    )


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode, port=5001)
