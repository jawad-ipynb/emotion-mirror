"""Emotion Mirror - Flask + OpenCV + Ollama vision model.
Login/signup, camera emotion detection, remembers faces, keeps emotion history."""
import base64, os, re, json, sqlite3, secrets
from pathlib import Path
import cv2, numpy as np, requests
from flask import Flask, g, jsonify, render_template, request, session
from werkzeug.security import generate_password_hash, check_password_hash

BASE = Path(__file__).parent
DATA = BASE / "data"; FACES = DATA / "faces"; FACES.mkdir(parents=True, exist_ok=True)
DB = DATA / "app.db"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llava")  # or moondream, llama3.2-vision, minicpm-v
EMOTIONS = ["happy", "sad", "angry", "surprised", "fearful", "disgusted", "neutral"]
MATCH_THRESHOLD = 75  # LBPH distance: lower = better match

app = Flask(__name__)
key_file = DATA / "secret.key"
if not key_file.exists(): key_file.write_text(secrets.token_hex(32))
app.secret_key = key_file.read_text()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------- database ----------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d: d.close()

def init_db():
    c = sqlite3.connect(DB)
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE, pw TEXT);
    CREATE TABLE IF NOT EXISTS people(id INTEGER PRIMARY KEY, user_id INT, name TEXT, UNIQUE(user_id,name));
    CREATE TABLE IF NOT EXISTS emotions(id INTEGER PRIMARY KEY, user_id INT, person TEXT,
        emotion TEXT, note TEXT, ts TEXT DEFAULT (datetime('now','localtime')));
    """); c.commit(); c.close()

def login_required(f):
    def w(*a, **k):
        if "uid" not in session: return jsonify(error="Please log in."), 401
        return f(*a, **k)
    w.__name__ = f.__name__; return w

# ---------- auth ----------
@app.get("/")
def index(): return render_template("index.html", model=OLLAMA_MODEL)

def creds():
    j = request.get_json(force=True)
    return (j.get("username") or "").strip().lower(), j.get("password") or ""

@app.post("/api/signup")
def signup():
    u, p = creds()
    if not re.fullmatch(r"[a-z0-9_]{3,20}", u): return jsonify(error="Username: 3-20 letters, numbers or _"), 400
    if len(p) < 6: return jsonify(error="Password must be at least 6 characters."), 400
    try:
        cur = db().execute("INSERT INTO users(username,pw) VALUES(?,?)", (u, generate_password_hash(p)))
        db().commit()
    except sqlite3.IntegrityError:
        return jsonify(error="That username is taken."), 409
    session["uid"], session["username"] = cur.lastrowid, u
    return jsonify(username=u)

@app.post("/api/login")
def login():
    u, p = creds()
    r = db().execute("SELECT * FROM users WHERE username=?", (u,)).fetchone()
    if not r or not check_password_hash(r["pw"], p): return jsonify(error="Wrong username or password."), 401
    session["uid"], session["username"] = r["id"], u
    return jsonify(username=u)

@app.post("/api/logout")
def logout(): session.clear(); return jsonify(ok=True)

@app.get("/api/me")
def me(): return jsonify(username=session.get("username"))

# ---------- vision helpers ----------
def decode(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

def find_face(img):
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0: return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return img[y:y+h, x:x+w], cv2.resize(gray[y:y+h, x:x+w], (200, 200))

_models = {}  # user_id -> (recognizer, label->name)
def recognizer(uid):
    if uid in _models: return _models[uid]
    imgs, labels, names = [], [], {}
    for i, d in enumerate(sorted((FACES / str(uid)).glob("*"))) if (FACES / str(uid)).exists() else []:
        names[i] = d.name
        for f in d.glob("*.jpg"):
            imgs.append(cv2.imread(str(f), 0)); labels.append(i)
    rec = None
    if imgs:
        rec = cv2.face.LBPHFaceRecognizer_create(); rec.train(imgs, np.array(labels))
    _models[uid] = (rec, names); return _models[uid]

def who_is(uid, gray_face):
    rec, names = recognizer(uid)
    if rec is None: return "Unknown"
    label, dist = rec.predict(gray_face)
    return names[label] if dist < MATCH_THRESHOLD else "Unknown"

def ask_ollama(face_bgr):
    ok, buf = cv2.imencode(".jpg", cv2.resize(face_bgr, (336, 336)))
    prompt = ("Look at the facial expression of the person. Reply ONLY with JSON: "
              '{"emotion": "<one of ' + ", ".join(EMOTIONS) + '>", "note": "<max 12 words why>"}')
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
        "model": OLLAMA_MODEL, "stream": False, "format": "json",
        "messages": [{"role": "user", "content": prompt,
                      "images": [base64.b64encode(buf).decode()]}]})
    r.raise_for_status()
    txt = r.json()["message"]["content"]
    try: j = json.loads(txt)
    except Exception: j = {"emotion": next((e for e in EMOTIONS if e in txt.lower()), "neutral"), "note": ""}
    emo = str(j.get("emotion", "neutral")).lower()
    return (emo if emo in EMOTIONS else "neutral"), str(j.get("note", ""))[:120]

# ---------- api ----------
@app.post("/api/analyze")
@login_required
def analyze():
    found = find_face(decode(request.get_json()["image"]))
    if not found: return jsonify(error="No face found. Face the camera in good light."), 422
    face_bgr, gray = found
    person = who_is(session["uid"], gray)
    try: emo, note = ask_ollama(face_bgr)
    except requests.RequestException as e:
        return jsonify(error=f"Ollama not reachable or model '{OLLAMA_MODEL}' missing. Run: ollama pull {OLLAMA_MODEL}"), 503
    db().execute("INSERT INTO emotions(user_id,person,emotion,note) VALUES(?,?,?,?)",
                 (session["uid"], person, emo, note)); db().commit()
    return jsonify(person=person, emotion=emo, note=note)

@app.post("/api/remember")
@login_required
def remember():
    j = request.get_json(); name = re.sub(r"[^\w .-]", "", j.get("name", "")).strip()[:30]
    if not name: return jsonify(error="Enter a name first."), 400
    saved = 0
    d = FACES / str(session["uid"]) / name; d.mkdir(parents=True, exist_ok=True)
    for im in j["images"]:
        found = find_face(decode(im))
        if found:
            cv2.imwrite(str(d / f"{len(list(d.glob('*.jpg')))}.jpg"), found[1]); saved += 1
    if not saved: return jsonify(error="No face found. Try again."), 422
    db().execute("INSERT OR IGNORE INTO people(user_id,name) VALUES(?,?)", (session["uid"], name)); db().commit()
    _models.pop(session["uid"], None)
    return jsonify(name=name, saved=saved)

@app.get("/api/people")
@login_required
def people():
    rows = db().execute("SELECT name FROM people WHERE user_id=? ORDER BY name", (session["uid"],)).fetchall()
    return jsonify([r["name"] for r in rows])

@app.delete("/api/people/<name>")
@login_required
def forget(name):
    import shutil
    shutil.rmtree(FACES / str(session["uid"]) / re.sub(r"[^\w .-]", "", name), ignore_errors=True)
    db().execute("DELETE FROM people WHERE user_id=? AND name=?", (session["uid"], name)); db().commit()
    _models.pop(session["uid"], None); return jsonify(ok=True)

@app.get("/api/history")
@login_required
def history():
    rows = db().execute("SELECT person,emotion,note,ts FROM emotions WHERE user_id=? ORDER BY id DESC LIMIT 20",
                        (session["uid"],)).fetchall()
    return jsonify([dict(r) for r in rows])

if __name__ == "__main__":
    init_db(); app.run(debug=False, port=5000)
