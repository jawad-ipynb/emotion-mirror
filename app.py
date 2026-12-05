"""Emotion Mirror - Flask + OpenCV + Ollama vision model.
Login/signup, camera emotion detection, remembers faces, keeps emotion history."""
import base64, os, re, json, sqlite3, secrets, datetime
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", OLLAMA_MODEL)  # text model for the companion, e.g. llama3.2
VALENCE = {"happy": 1, "surprised": .3, "neutral": 0, "fearful": -.5, "disgusted": -.6, "angry": -.7, "sad": -.8}
MATCH_THRESHOLD = 75  # face match distance: lower = stricter

app = Flask(__name__)
key_file = DATA / "secret.key"
if not key_file.exists(): key_file.write_text(secrets.token_hex(32))
app.secret_key = key_file.read_text()
detector = cv2.CascadeClassifier(os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""),
                                              "haarcascade_frontalface_default.xml"))
if detector.empty(): raise SystemExit("Face detector file not found. Try: pip install --upgrade opencv-contrib-python")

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
    CREATE TABLE IF NOT EXISTS chat(id INTEGER PRIMARY KEY, user_id INT, role TEXT, content TEXT, ts TEXT DEFAULT (datetime('now','localtime')));
    CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY, user_id INT, person TEXT, fact TEXT);
    """)
    for col in ("confidence INT", "secondary TEXT"):
        try: c.execute("ALTER TABLE emotions ADD COLUMN " + col)
        except sqlite3.OperationalError: pass
    c.commit(); c.close()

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

class PixelNN:
    """Fallback face matcher, used only if cv2.face (opencv-contrib) is unavailable."""
    def _v(self, im):
        v = cv2.resize(im, (48, 48)).astype(np.float32).ravel(); v -= v.mean()
        return v / (np.linalg.norm(v) + 1e-6)
    def train(self, imgs, labels): self.X = np.stack([self._v(i) for i in imgs]); self.y = list(labels)
    def predict(self, im):
        sim = self.X @ self._v(im); i = int(np.argmax(sim)); return self.y[i], float((1 - sim[i]) * 500)

def make_recognizer():
    try: return cv2.face.LBPHFaceRecognizer_create()
    except AttributeError: return PixelNN()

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
        rec = make_recognizer(); rec.train(imgs, np.array(labels))
    _models[uid] = (rec, names); return _models[uid]

def who_is(uid, gray_face):
    rec, names = recognizer(uid)
    if rec is None: return "Unknown", 999
    label, dist = rec.predict(gray_face)
    return (names[label], dist) if dist < MATCH_THRESHOLD else ("Unknown", dist)

def ollama(model, messages, fmt=None, temp=0.1):
    body = {"model": model, "messages": messages, "stream": False, "keep_alive": "15m",
            "options": {"temperature": temp}}
    if fmt: body["format"] = fmt
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=180); r.raise_for_status()
    return r.json()["message"]["content"]

def parse_json(txt):
    try: return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        try: return json.loads(m.group(0)) if m else {}
        except Exception: return {}

PROMPT = ("You are a careful facial-expression analyst. Describe only what is visible on the face, then decide. "
 "Rules: a relaxed face is neutral. Pick surprised ONLY if eyebrows are clearly raised AND eyes/mouth are wide open. "
 "Pick happy for a smile or raised cheeks. Ignore the background. "
 'Reply ONLY JSON: {"eyebrows":"","eyes":"","mouth":"","emotion":"LIST","secondary":"LIST or none","confidence":0-100}. '
 "Each description max 6 words.").replace("LIST", "|".join(EMOTIONS))

def analyze_face(face_bgr):
    _, buf = cv2.imencode(".jpg", cv2.resize(face_bgr, (336, 336)))
    j = parse_json(ollama(OLLAMA_MODEL, [{"role": "user", "content": PROMPT,
                  "images": [base64.b64encode(buf).decode()]}], fmt="json"))
    emo = str(j.get("emotion", "neutral")).lower().strip()
    emo = emo if emo in EMOTIONS else "neutral"
    sec = str(j.get("secondary", "none")).lower().strip()
    try: conf = max(1, min(100, int(j.get("confidence", 60))))
    except Exception: conf = 60
    cues = ", ".join(str(j.get(k, "")) for k in ("eyebrows", "eyes", "mouth") if j.get(k))[:140]
    return emo, (sec if sec in EMOTIONS else None), conf, cues

@app.post("/api/analyze")
@login_required
def analyze():
    uid = session["uid"]
    faces = [f for f in (find_face(decode(i)) for i in request.get_json()["images"]) if f]
    if not faces: return jsonify(error="No face found. Face the camera in good light."), 422
    ids = [who_is(uid, g) for _, g in faces]
    person = Counter(n for n, _ in ids).most_common(1)[0][0]
    try:
        with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda f: analyze_face(f[0]), faces))
    except requests.RequestException:
        return jsonify(error=f"Ollama not reachable or model '{OLLAMA_MODEL}' missing. Run: ollama pull {OLLAMA_MODEL}"), 503
    score = Counter()
    for e, _, c, _ in res: score[e] += c          # confidence-weighted vote across frames
    emo = score.most_common(1)[0][0]
    conf = round(100 * score[emo] / sum(score.values()))
    sec = next((s for e, s, _, _ in res if e == emo and s and s != emo), None)
    cues = next(c for e, _, _, c in res if e == emo)
    if person != "Unknown":                         # self-improving: learn from confident matches
        d = FACES / str(uid) / person
        if min(dd for n, dd in ids if n == person) < 45 and len(list(d.glob("*.jpg"))) < 30:
            cv2.imwrite(str(d / f"auto{secrets.token_hex(3)}.jpg"), faces[0][1]); _models.pop(uid, None)
    db().execute("INSERT INTO emotions(user_id,person,emotion,note,confidence,secondary) VALUES(?,?,?,?,?,?)",
                 (uid, person, emo, cues, conf, sec)); db().commit()
    return jsonify(person=person, emotion=emo, note=cues, confidence=conf, secondary=sec)

@app.post("/api/chat")
@login_required
def chat():
    uid, d, j = session["uid"], db(), request.get_json()
    msg = (j.get("message") or "").strip(); person = j.get("person") or session["username"]
    recent = [r["emotion"] for r in d.execute(
        "SELECT emotion FROM emotions WHERE user_id=? AND person=? ORDER BY id DESC LIMIT 10", (uid, person))]
    if not recent:
        recent = [r["emotion"] for r in d.execute("SELECT emotion FROM emotions WHERE user_id=? ORDER BY id DESC LIMIT 10", (uid,))]
    mem = [r["fact"] for r in d.execute("SELECT fact FROM memories WHERE user_id=? AND person=? ORDER BY id DESC LIMIT 12", (uid, person))]
    hist = [{"role": r["role"], "content": r["content"]} for r in reversed(d.execute(
        "SELECT role,content FROM chat WHERE user_id=? ORDER BY id DESC LIMIT 8", (uid,)).fetchall())]
    system = (f"You are Mirror, a warm, perceptive companion who can see {person} through their camera. "
      f"Local time: {datetime.datetime.now():%A %H:%M}. Current emotion: {recent[0] if recent else 'unknown'}. "
      f"Recent emotions, newest first: {', '.join(recent) or 'none'}. Things you remember about {person}: {'; '.join(mem) or 'nothing yet'}. "
      "Reply in max 3 short sentences. Notice mood changes, use what you remember, ask at most one gentle question, never diagnose. "
      'Reply ONLY JSON: {"reply":"...","remember":"a lasting personal fact the user just shared, else empty string"}')
    user = msg or "(I just pressed check. React to how I look right now.)"
    try: out = parse_json(ollama(CHAT_MODEL, [{"role": "system", "content": system}] + hist +
                                 [{"role": "user", "content": user}], fmt="json", temp=0.7))
    except requests.RequestException: return jsonify(error="Chat model not reachable."), 503
    reply = str(out.get("reply") or "I'm here.")[:500]
    if msg: d.execute("INSERT INTO chat(user_id,role,content) VALUES(?,?,?)", (uid, "user", msg))
    d.execute("INSERT INTO chat(user_id,role,content) VALUES(?,?,?)", (uid, "assistant", reply))
    fact = str(out.get("remember") or "").strip()[:200]
    if msg and fact: d.execute("INSERT INTO memories(user_id,person,fact) VALUES(?,?,?)", (uid, person, fact))
    d.commit(); return jsonify(reply=reply)

@app.get("/api/insights")
@login_required
def insights():
    rows = db().execute("SELECT emotion,ts FROM emotions WHERE user_id=? AND ts>=datetime('now','-14 days','localtime') ORDER BY id",
                        (session["uid"],)).fetchall()
    if not rows: return jsonify(daily=[], summary="No data yet. Run a few checks and patterns will appear here.")
    day, hour = {}, {}
    for r in rows:
        v = VALENCE[r["emotion"]]; day.setdefault(r["ts"][:10], []).append(v); hour.setdefault(int(r["ts"][11:13]), []).append(v)
    daily = [{"day": k, "score": round(sum(v) / len(v), 2)} for k, v in day.items()]
    top, n = Counter(r["emotion"] for r in rows).most_common(1)[0], len(rows)
    s = f"Mostly {top[0]} ({round(100*top[1]/n)}% of {n} checks)."
    hs = {h: sum(v) / len(v) for h, v in hour.items() if len(v) >= 2}
    if hs: s += f" You tend to feel best around {max(hs, key=hs.get):02d}:00."
    vals = [VALENCE[r["emotion"]] for r in rows]
    if n >= 6:
        a, b = sum(vals[-3:]) / 3, sum(vals[-6:-3]) / 3
        s += " Lately your mood is " + ("improving." if a - b > .25 else "dipping." if b - a > .25 else "steady.")
    return jsonify(daily=daily, summary=s)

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
@app.post("/api/contact")
def contact():
    j = request.get_json(force=True)
    name, email, msg = [(j.get(k) or "").strip() for k in ("name", "email", "message")]
    if not name or "@" not in email or not msg:
        return jsonify(error="Please fill in your name, a valid email and a message."), 400
    c = db()
    c.execute("CREATE TABLE IF NOT EXISTS contact(id INTEGER PRIMARY KEY, name TEXT, email TEXT, message TEXT, "
              "ts TEXT DEFAULT (datetime('now','localtime')))")
    c.execute("INSERT INTO contact(name,email,message) VALUES(?,?,?)", (name[:80], email[:120], msg[:2000]))
    c.commit(); return jsonify(ok=True)
if __name__ == "__main__":
    init_db(); app.run(debug=False, port=5000)