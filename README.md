# Review Sentiment Analyser

    pip install -r requirements.txt
    python train.py sample.csv
    python app.py

Open http://localhost:5000

`sample.csv` is made-up, repetitive data only to check that the app runs. Its scores are meaningless.
For the project, use a real CSV with columns `text,rating`.

Render: Build `pip install -r requirements.txt && python train.py sample.csv`, Start `gunicorn app:app`.
