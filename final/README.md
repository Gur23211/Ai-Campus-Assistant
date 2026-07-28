# Campus.ai + CampusHub — Merged Project

Both of your original projects are now one Flask app.

## Run it
```
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000 — it redirects straight to the login page.

## What's inside
- `app.py` — one backend: signup/login/logout + SQLite users, the AI chat
  assistant (TF-IDF FAQ matcher), the Lost & Found API with ML-based
  match suggestions, and profile view/edit.
- `templates/index.html` — landing page with the new navbar:
  **Home → Dashboard → Lost & Found → About → Profile → Log out**
- `templates/dashboard.html` — your full CampusHub SPA (AI chat, Lost &
  Found, campus map, faculty directory, placements, events, notices),
  now personalized with the real logged-in user instead of the old
  hardcoded "Rohit Sharma".
- `templates/profile.html` — new page: view your signup info, a masked
  password field, and an **Edit Profile** button to update your name,
  email, student ID, or set a new password.
- `templates/login.html`, `signup.html`, `explore_campus.html` — carried
  over from Campus.ai, lightly updated for the new routes.
- `campus.db` — SQLite database of registered users (auto-created on
  first run if missing).
- `data/lostfound.json` — Lost & Found items (auto-created on first run).

## Access control
- Every real page (`/`, `/dashboard`, `/explore-campus`, `/profile`) and
  every API (`/api/chat`, `/api/lostfound`) requires login — you're
  bounced to `/login` (or get a 401 for API calls) otherwise.
- Only `/login` and `/signup` are open to everyone.

## Signup duplicate check
Signing up with an email or student ID that's already registered shows
a clear error — *"This email is already registered"* or *"This student
ID is already registered"* — and points you to log in instead.

## Navbar → Dashboard deep-linking
The **Lost & Found** navbar button goes to `/dashboard#lostfound`, which
opens straight to the Lost & Found view inside the dashboard instead of
landing on the generic Dashboard view.

## Profile
- Click **Profile** in the navbar (or the sidebar avatar inside the
  dashboard) to see your account: full name, email, student ID, and a
  masked password field.
- **Edit Profile** lets you change your name/email/student ID (with the
  same duplicate checks as signup), and optionally set a new password
  by entering your current password + a new one.
