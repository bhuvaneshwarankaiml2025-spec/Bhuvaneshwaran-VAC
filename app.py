import os, sqlite3, joblib
from contextlib import closing
from flask import Flask, request, jsonify

app = Flask(__name__)
DB = "reviews.db"
if not os.path.exists("model.joblib"):
    raise SystemExit("Run first: python train.py sample.csv")
model = joblib.load("model.joblib")

def query(sql, args=()):
    with closing(sqlite3.connect(DB)) as con, con:
        return con.execute(sql, args).fetchall()

query("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, text TEXT, label TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)")

@app.get("/")
def home():
    return app.send_static_file("index.html")

@app.post("/api/analyse")
def analyse():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text or len(text) > 2000:
        return jsonify(error="Enter 1 to 2000 characters."), 400
    vec = model.named_steps["tfidf"]
    if vec.transform([text]).nnz == 0:
        return jsonify(label="Unknown", why="The model has not seen any of these words.")
    label = model.predict([text])[0]
    words = text.lower().split()
    why = "Predicted by the trained TF-IDF model."
    if len(words) < 4: why += " Very short review: low evidence."
    if "not" in words or "but" in words: why += " Negation or mixed opinion may mislead it."
    why += " Sarcasm can be missed."
    query("INSERT INTO reviews(text,label) VALUES(?,?)", (text, label))
    return jsonify(label=label, why=why)

@app.get("/api/history")
def history():
    rows = query("SELECT text,label FROM reviews ORDER BY id DESC LIMIT 10")
    return jsonify([{"text": t, "label": l} for t, l in rows])

if __name__ == "__main__":
    app.run(port=5000)
