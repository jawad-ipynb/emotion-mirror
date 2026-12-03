# Emotion Mirror
Flask website: sign up / log in, camera emotion detection via your local Ollama vision model,
remembers faces (OpenCV LBPH), and keeps recent emotion history. Everything stays on your laptop.

## Setup
1. Install Python 3.10+ and Ollama, then pull a vision model:
   ollama pull llava          (faster/smaller: ollama pull moondream)
2. pip install -r requirements.txt
3. python app.py   ->  open http://localhost:5000

Use another model:  set OLLAMA_MODEL=moondream   (Windows)  /  export OLLAMA_MODEL=moondream  (Mac/Linux)

## Use
- Sign up, allow the camera, press "Check my emotion".
- To be recognised: type a name, press "Save this face" (captures 5 photos). Add more later for better accuracy.
- Tune recognition strictness with MATCH_THRESHOLD in app.py (lower = stricter).
Data is stored in ./data (SQLite DB + face crops).
