#!/usr/bin/env python3
"""
app.py — merged Campus.ai + CampusHub (GNDEC IT Dept Portal) backend.

Combines:
  - Auth (signup / login / logout) + SQLite user accounts   [from campus_ai]
  - Landing page, Explore Campus                             [from campus_ai]
  - Full CampusHub dashboard (AI chat, Lost & Found, map,
    faculty directory, placements, events, notices)          [from gndec-it-dept-portal]
  - Profile page (view + edit signup info, change password)  [new]

Run:
    pip install -r requirements.txt
    python app.py
Then open:
    http://127.0.0.1:5000
"""
import json
import os
import re
import sqlite3
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, g, jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "campus.db")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
LOSTFOUND_FILE = os.path.join(DATA_DIR, "lostfound.json")

app = Flask(__name__)
# In production, set a real secret via: export SECRET_KEY="something-long-and-random"
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")


# =============================================================== database
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name     TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            student_id    TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL
        )
        """
    )
    db.commit()
    db.close()


def get_current_user():
    """Fetch the full row for the logged-in user, or None."""
    if "user_id" not in session:
        return None
    db = get_db()
    return db.execute(
        "SELECT * FROM users WHERE id = ?", (session["user_id"],)
    ).fetchone()


def initials_for(full_name: str) -> str:
    parts = [p for p in full_name.strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


# ============================================================= decorators
def login_required(view):
    """Blocks a page unless someone is logged in, then sends them to /login."""
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue — this area needs an account.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped_view


def api_login_required(view):
    """Same idea, but for JSON endpoints — returns 401 instead of redirecting."""
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "Please log in to continue."}), 401
        return view(*args, **kwargs)
    return wrapped_view


# ==================================================================== auth
@app.route("/signup", methods=["GET", "POST"])
def signup():
    # Already logged in? No need to sign up again.
    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        full_name = request.form.get("fullName", "").strip()
        email = request.form.get("email", "").strip().lower()
        student_id = request.form.get("studentId", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirmPassword", "")
        terms_accepted = request.form.get("terms")

        if not all([full_name, email, student_id, password, confirm_password]):
            flash("Please fill in every field.", "error")
            return redirect(url_for("signup"))

        if not terms_accepted:
            flash("You must agree to the Terms & Conditions to continue.", "error")
            return redirect(url_for("signup"))

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return redirect(url_for("signup"))

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return redirect(url_for("signup"))

        db = get_db()

        # Check email and student ID separately so the message is specific.
        existing_email = db.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing_email:
            flash("This email is already registered. Please log in instead.", "error")
            return redirect(url_for("signup"))

        existing_id = db.execute(
            "SELECT id FROM users WHERE student_id = ?", (student_id,)
        ).fetchone()
        if existing_id:
            flash("This student ID is already registered. Please log in instead.", "error")
            return redirect(url_for("signup"))

        db.execute(
            "INSERT INTO users (full_name, email, student_id, password_hash) "
            "VALUES (?, ?, ?, ?)",
            (full_name, email, student_id, generate_password_hash(password)),
        )
        db.commit()

        flash("Account created successfully! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Incorrect email or password.", "error")
            return redirect(url_for("login"))

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]

        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


# ============================================================= main pages
@app.route("/")
@login_required
def index():
    user = get_current_user()
    return render_template("index.html", user=user)


@app.route("/dashboard")
@login_required
def dashboard():
    user = get_current_user()
    return render_template(
        "dashboard.html",
        user=user,
        initials=initials_for(user["full_name"]),
    )


@app.route("/explore-campus")
@login_required
def explore_campus():
    user = get_current_user()
    return render_template("explore_campus.html", user=user)


# =================================================================profile
@app.route("/profile", methods=["GET"])
@login_required
def profile():
    user = get_current_user()
    return render_template(
        "profile.html",
        user=user,
        initials=initials_for(user["full_name"]),
    )


@app.route("/profile/edit", methods=["POST"])
@login_required
def profile_edit():
    db = get_db()
    user = get_current_user()

    full_name = request.form.get("fullName", "").strip()
    email = request.form.get("email", "").strip().lower()
    student_id = request.form.get("studentId", "").strip()
    current_password = request.form.get("currentPassword", "")
    new_password = request.form.get("newPassword", "")
    confirm_new_password = request.form.get("confirmNewPassword", "")

    if not all([full_name, email, student_id]):
        flash("Name, email and student ID can't be empty.", "error")
        return redirect(url_for("profile"))

    # Uniqueness checks (excluding the current user)
    dupe_email = db.execute(
        "SELECT id FROM users WHERE email = ? AND id != ?", (email, user["id"])
    ).fetchone()
    if dupe_email:
        flash("This email is already registered to another account.", "error")
        return redirect(url_for("profile"))

    dupe_id = db.execute(
        "SELECT id FROM users WHERE student_id = ? AND id != ?", (student_id, user["id"])
    ).fetchone()
    if dupe_id:
        flash("This student ID is already registered to another account.", "error")
        return redirect(url_for("profile"))

    # Password change is optional — only touched if the user filled it in.
    new_password_hash = user["password_hash"]
    if new_password or confirm_new_password or current_password:
        if not check_password_hash(user["password_hash"], current_password):
            flash("Current password is incorrect.", "error")
            return redirect(url_for("profile"))
        if new_password != confirm_new_password:
            flash("New passwords do not match.", "error")
            return redirect(url_for("profile"))
        if len(new_password) < 6:
            flash("New password must be at least 6 characters long.", "error")
            return redirect(url_for("profile"))
        new_password_hash = generate_password_hash(new_password)

    db.execute(
        "UPDATE users SET full_name = ?, email = ?, student_id = ?, password_hash = ? "
        "WHERE id = ?",
        (full_name, email, student_id, new_password_hash, user["id"]),
    )
    db.commit()

    session["user_name"] = full_name
    flash("Profile updated successfully.", "success")
    return redirect(url_for("profile"))


# ===========================================================================
# AI CHAT ASSISTANT — TF-IDF + cosine similarity FAQ matcher
# ===========================================================================
ROOMS = [
    {"dept": "New-IT building", "floor": "1st Floor", "room": "F-118"},
    {"dept": "New-IT building", "floor": "1st Floor", "room": "F-119"},
    {"dept": "MBA Block", "floor": "2nd Floor", "room": "S-213"},
    {"dept": "New-IT building", "floor": "2nd Floor", "room": "S-220"},
    {"dept": "New-IT building", "floor": "2nd Floor", "room": "S-221"},
    {"dept": "IT Department", "floor": "2nd Floor", "room": "DBMS Lab"},
    {"dept": "IT Department", "floor": "2nd Floor", "room": "OS Lab"},
    {"dept": "IT Department", "floor": "2nd Floor", "room": "WD Lab"},
    {"dept": "IT Department", "floor": "2nd Floor", "room": "HPC Lab"},
    {"dept": "New-IT building", "floor": "1st Floor", "room": "HW Lab"},
    {"dept": "New-IT building", "floor": "2nd Floor", "room": "IOT Lab"},
    {"dept": "IT Department", "floor": "Ground Floor", "room": "PL Lab"},
    {"dept": "ME Department", "floor": "1st Floor", "room": "CAD Lab"},
    {"dept": "MBA Block", "floor": "1st Floor", "room": "Computer Lab"},
    {"dept": "IT Department", "floor": "1st Floor", "room": "CE Lab"},
    {"dept": "ME Department", "floor": "1st Floor", "room": "CGL Lab"},
    {"dept": "EE Department", "floor": "1st Floor", "room": "Computer Lab"},
    {"dept": "IT Department", "floor": "Ground Floor", "room": "T&P Seminar Hall"},
    {"dept": "CSE Department", "floor": "1st Floor", "room": "Department Library"},
    {"dept": "MBA Block", "floor": "2nd Floor", "room": "S-214"},
]

ROOM_ALIASES = {
    "dbms": "DBMS Lab", "os lab": "OS Lab", "operating system": "OS Lab",
    "wd": "WD Lab", "web development": "WD Lab", "hpc": "HPC Lab",
    "hw": "HW Lab", "hardware": "HW Lab", "iot": "IOT Lab", "pl": "PL Lab",
    "programming lab": "PL Lab", "cad": "CAD Lab", "ce lab": "CE Lab",
    "cgl": "CGL Lab", "t&p": "T&P Seminar Hall", "seminar hall": "T&P Seminar Hall",
    "dept library": "Department Library", "department library": "Department Library",
    "f-118": "F-118", "f118": "F-118", "f-119": "F-119", "f119": "F-119",
    "s-213": "S-213", "s213": "S-213", "s-220": "S-220", "s220": "S-220",
    "s-221": "S-221", "s221": "S-221", "s-214": "S-214", "s214": "S-214",
}


def _word_in(needle: str, haystack: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


def match_room(user_message: str):
    msg = user_message.lower()
    for alias, room_name in ROOM_ALIASES.items():
        if _word_in(alias, msg):
            for r in ROOMS:
                if r["room"] == room_name:
                    return r
    for r in ROOMS:
        if _word_in(r["room"].lower(), msg):
            return r
    return None


def is_general_room_query(user_message: str) -> bool:
    msg = user_message.lower()
    keywords = ["lab", "labs", "classroom", "classrooms", "rooms", "room no"]
    return any(k in msg for k in keywords)


def is_lost_and_found_query(user_message: str) -> bool:
    msg = user_message.lower()
    keywords = [
        "lost and found", "lost my", "i lost", "misplaced", "found a",
        "found an", "i found", "report lost", "lost something", "lost item",
    ]
    return any(k in msg for k in keywords)


ROOM_TIMING = "8:30 AM – 4:30 PM (Mon–Fri)"


def rooms_list_answer() -> str:
    rows = "".join(
        f"<tr><td style='padding:4px 10px 4px 0;'>{r['room']}</td>"
        f"<td style='padding:4px 10px;color:#6c5ce7;'>{r['dept']}</td>"
        f"<td style='padding:4px 0;color:#888;'>{r['floor']}</td></tr>"
        for r in ROOMS
    )
    return (
        "We have <b>30+ Labs &amp; Classrooms</b> across campus. Here's the full list:"
        f"<table style='margin-top:8px;border-collapse:collapse;font-size:13px;'>{rows}</table>"
        f"<div style='margin-top:8px;color:#888;font-size:12.5px;'>🕒 Timings: {ROOM_TIMING}</div>"
    )


KB = [
    {
        "keys": ["library timings", "library hours", "when is the library open"],
        "answer": "The Central Library is open from 8:00 AM to 8:00 PM, Monday to Saturday. It will remain closed on 16 May for a Staff Training Program.",
        "chips": [
            {"icon": "📍", "label": "Show on Map", "query": "Show the library on the map"},
            {"icon": "📚", "label": "Issue a Book", "query": "How do I issue a book from the library?"},
        ],
    },
    {
        "keys": ["hostel rules", "hostel timing", "hostel warden", "hostel check in"],
        "answer": "Hostel check-in is from 6:00 AM to 10:00 PM. For any hostel-related issue, you can reach the warden's office on the ground floor of Hostel Block A.",
        "chips": [
            {"icon": "🏠", "label": "Hostel Rules", "query": "What are the hostel rules?"},
            {"icon": "👤", "label": "Contact Warden", "query": "How do I contact the hostel warden?"},
        ],
    },
    {
        "keys": ["bus route", "bus timing", "next bus", "campus bus"],
        "answer": "Campus buses run every 20 minutes from 7:30 AM to 6:30 PM, covering City Center, Railway Station, and North Campus routes.",
        "chips": [
            {"icon": "🚌", "label": "Route Map", "query": "Show me the bus route map"},
            {"icon": "⏰", "label": "Next Bus", "query": "When is the next bus from City Center?"},
        ],
    },
    {
        "keys": [
            "placement drive", "tcs digital", "infosys", "wipro", "job eligibility",
            "placement eligibility", "placement", "placements", "placement drives",
        ],
        "answer": "Taking you to the Placement Drives page — TCS Digital, Infosys, and Wipro are currently listed there.",
        "chips": [],
        "navigate": "view-placements",
    },
    {
        "keys": [
            "upcoming events", "hackathon", "workshop", "sports meet", "events",
            "event", "any events", "show events", "whats happening", "what's happening",
        ],
        "answer": "Upcoming events: AI Workshop on 15 May at the Seminar Hall, Hackathon 2026 on 22 May at the Auditorium, and the Sports Meet on 30 May at the College Ground. Taking you to the Events page now…",
        "chips": [
            {"icon": "📅", "label": "Full Calendar", "query": "Show me the full events calendar"},
            {"icon": "📝", "label": "Register", "query": "How do I register for the Hackathon?"},
        ],
        "navigate": "view-events",
    },
    {
        "keys": [
            "campus map", "explore campus", "campus tour", "map of campus",
            "show me the campus", "campus locations",
        ],
        "answer": "Here's the full campus map — tap any building or facility to see details. Taking you there now…",
        "chips": [],
        "navigate": "view-map",
    },
    {
        "keys": [
            "faculty directory", "contact a professor", "find a teacher", "teacher",
            "teachers", "faculty", "professor", "who teaches", "teaches", "hod",
            "show me the teachers", "show faculty", "faculty members",
        ],
        "answer": "We have 20+ faculty members in the IT Department. Taking you to the Faculty Directory now…",
        "chips": [],
        "navigate": "view-faculty",
    },
    {
        "keys": [
            "latest notice", "notice board", "new notice", "recent notice",
            "notices", "any notice", "notification board",
        ],
        "answer": "Here's the latest from the IT Department notice board. Taking you there now…",
        "chips": [],
        "navigate": "view-notices",
    },
    {
        "keys": [
            "lost and found", "report lost item", "found an item", "i lost my",
            "lost my", "lost something", "misplaced", "found something",
            "i found", "found a", "i found a",
        ],
        "answer": "Taking you to the Lost &amp; Found section — you can check recently reported items or report a new one there.",
        "chips": [],
        "navigate": "view-lostfound",
    },
    {
        "keys": ["how many departments", "list of departments", "which department"],
        "answer": "This portal covers the <b>IT Department</b> only.",
        "chips": [],
    },
    {
        "keys": ["thank you", "thanks a lot"],
        "answer": "You're welcome! Let me know if there's anything else about campus I can help with. 😊",
        "chips": [],
    },
    {
        "keys": ["hello", "hi there", "hey"],
        "answer": "Hello! 👋 How can I help you today?",
        "chips": [],
    },
]

FALLBACK_REPLY = {
    "answer": "I'm not fully sure about that yet, but I can help with labs, library, hostel, bus routes, placements, events, or faculty info. Try asking about one of these!",
    "chips": [
        {"icon": "🧪", "label": "DBMS Lab", "query": "Where is the DBMS Lab?"},
        {"icon": "💼", "label": "Placements", "query": "Tell me about upcoming placement drives"},
        {"icon": "📅", "label": "Events", "query": "What events are coming up?"},
    ],
}

_kb_texts = [" ".join(entry["keys"]) for entry in KB]
_vectorizer = TfidfVectorizer(stop_words="english")
_kb_matrix = _vectorizer.fit_transform(_kb_texts)

SIMILARITY_THRESHOLD = 0.15


def match_faq(user_message: str):
    if not user_message.strip():
        return None
    user_vec = _vectorizer.transform([user_message])
    sims = cosine_similarity(user_vec, _kb_matrix)[0]
    best_idx = sims.argmax()
    if sims[best_idx] < SIMILARITY_THRESHOLD:
        return None
    return KB[best_idx]


@app.route("/api/chat", methods=["POST"])
@api_login_required
def api_chat():
    body = request.get_json(force=True) or {}
    message = body.get("message", "")

    room = match_room(message)
    if room:
        answer = (
            f"<b>{room['room']}</b> is located in the {room['dept']}, {room['floor']}."
            f"<br><span style='color:#888;font-size:12.5px;'>🕒 Timings: {ROOM_TIMING}</span>"
        )
        return jsonify({"answer": answer, "chips": [], "navigate": None})

    if is_general_room_query(message):
        return jsonify({"answer": rooms_list_answer(), "chips": [], "navigate": None})

    if is_lost_and_found_query(message):
        return jsonify({
            "answer": "Taking you to the Lost &amp; Found section — you can check recently reported items or report a new one there.",
            "chips": [],
            "navigate": "view-lostfound",
        })

    match = match_faq(message)
    if match:
        return jsonify({
            "answer": match["answer"],
            "chips": match["chips"],
            "navigate": match.get("navigate"),
        })
    return jsonify({**FALLBACK_REPLY, "navigate": None})


# ===========================================================================
# LOST & FOUND — server-side storage + ML similarity matching
# ===========================================================================
DEFAULT_ITEMS = [
    {"id": 1, "type": "lost", "icon": "👛", "name": "Black Wallet", "place": "Lost near Canteen", "date": "10 May 2026"},
    {"id": 2, "type": "lost", "icon": "💧", "name": "Blue Water Bottle", "place": "Lost near Sports Complex", "date": "8 May 2026"},
    {"id": 3, "type": "lost", "icon": "🪪", "name": "ID Card", "place": "Lost in Library", "date": "5 May 2026"},
    {"id": 4, "type": "found", "icon": "🔑", "name": "Set of Keys", "place": "Found near Main Gate", "date": "12 May 2026"},
    {"id": 5, "type": "found", "icon": "☂️", "name": "Grey Umbrella", "place": "Found in Cafeteria", "date": "9 May 2026"},
    {"id": 6, "type": "found", "icon": "📓", "name": "Notebook", "place": "Found in Lecture Hall 3", "date": "6 May 2026"},
]


def _load_items():
    if os.path.exists(LOSTFOUND_FILE):
        with open(LOSTFOUND_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    _save_items(DEFAULT_ITEMS)
    return list(DEFAULT_ITEMS)


def _save_items(items):
    with open(LOSTFOUND_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def _next_id(items):
    return (max((it["id"] for it in items), default=0)) + 1


def find_similar_items(new_item, items, opposite_type, top_n=3):
    candidates = [it for it in items if it["type"] == opposite_type]
    if not candidates:
        return []

    texts = [f"{it['name']} {it['place']}" for it in candidates]
    query_text = f"{new_item['name']} {new_item['place']}"

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform(texts + [query_text])
    except ValueError:
        return []

    query_vec = matrix[-1]
    item_vecs = matrix[:-1]
    sims = cosine_similarity(query_vec, item_vecs)[0]

    ranked = sorted(zip(candidates, sims), key=lambda x: x[1], reverse=True)
    return [
        {**it, "similarity": round(float(sim), 3)}
        for it, sim in ranked[:top_n]
        if sim > 0.1
    ]


@app.route("/api/lostfound", methods=["GET"])
@api_login_required
def api_lostfound_list():
    item_type = request.args.get("type", "lost")
    items = _load_items()
    filtered = [it for it in items if it["type"] == item_type]
    return jsonify({"items": filtered})


@app.route("/api/lostfound", methods=["POST"])
@api_login_required
def api_lostfound_create():
    body = request.get_json(force=True) or {}
    items = _load_items()

    reporter = get_current_user()
    new_item = {
        "id": _next_id(items),
        "type": body.get("type", "lost"),
        "icon": body.get("icon", "📦"),
        "name": body.get("name", "Unnamed item"),
        "place": body.get("place", "Location not specified"),
        "date": body.get("date", datetime.today().strftime("%d %b %Y")),
        "description": body.get("description", ""),
        "photo": body.get("photo"),
        "reported_by": reporter["id"] if reporter else None,
        "reporter_name": reporter["full_name"] if reporter else "Unknown",
    }
    items.append(new_item)
    _save_items(items)

    opposite = "found" if new_item["type"] == "lost" else "lost"
    matches = find_similar_items(new_item, items, opposite)

    return jsonify({"item": new_item, "possible_matches": matches})


@app.route("/api/lostfound/<int:item_id>", methods=["PATCH"])
@api_login_required
def api_lostfound_update(item_id):
    body = request.get_json(force=True) or {}
    items = _load_items()
    for it in items:
        if it["id"] == item_id:
            if "type" in body:
                it["type"] = body["type"]
            if "icon" in body:
                it["icon"] = body["icon"]
            _save_items(items)
            return jsonify({"item": it})
    return jsonify({"error": "Item not found"}), 404


@app.route("/api/lostfound/<int:item_id>", methods=["DELETE"])
@api_login_required
def api_lostfound_delete(item_id):
    items = _load_items()
    items = [it for it in items if it["id"] != item_id]
    _save_items(items)
    return jsonify({"deleted": True})


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
