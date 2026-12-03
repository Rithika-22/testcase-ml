"""Test case selection service.

Trains a classifier on historical test outcomes and uses it to pick the test
cases most likely to catch a failure, so a regression suite can be cut down
without losing much fault detection.

    pip install -r requirements.txt
    python app.py
"""

import io
import os

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from selector import REQUIRED_COLUMNS, SuiteReducer

app = Flask(__name__)
CORS(app)  # the React front end runs on a different port in development

MAX_UPLOAD_MB = 10
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/schema")
def schema():
    """What a valid upload has to contain. The front end shows this."""
    return jsonify({
        "required_columns": REQUIRED_COLUMNS,
        "description": {
            "test_id": "identifier for the test case",
            "duration": "how long it takes to run, in seconds",
            "times_run": "how many times it has been executed historically",
            "times_failed": "how many of those runs failed",
            "last_result": "pass or fail, the most recent outcome",
            "lines_covered": "lines of code the test exercises",
        },
        "max_upload_mb": MAX_UPLOAD_MB,
    })


@app.post("/api/select")
def select():
    """Upload a CSV of test cases, get back the subset worth running.

    Optional form fields:
        model    random_forest (default) or svm
        budget   fraction of the suite to keep, 0.1 to 1.0 (default 0.5)
    """
    if "file" not in request.files:
        return jsonify({"error": "no file uploaded; send a CSV as 'file'"}), 400

    upload = request.files["file"]
    if not upload.filename.lower().endswith(".csv"):
        return jsonify({"error": "that is not a .csv file"}), 400

    try:
        frame = pd.read_csv(io.BytesIO(upload.read()))
    except Exception as e:
        return jsonify({"error": f"could not read that CSV: {e}"}), 400

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        return jsonify({
            "error": "the CSV is missing required columns",
            "missing": missing,
            "required": REQUIRED_COLUMNS,
        }), 400

    if len(frame) < 20:
        return jsonify({
            "error": "need at least 20 test cases to train on",
            "received": len(frame),
        }), 400

    model = request.form.get("model", "random_forest")
    if model not in ("random_forest", "svm"):
        return jsonify({"error": "model must be random_forest or svm"}), 400

    try:
        budget = float(request.form.get("budget", 0.5))
    except ValueError:
        return jsonify({"error": "budget must be a number"}), 400
    if not 0.1 <= budget <= 1.0:
        return jsonify({"error": "budget must be between 0.1 and 1.0"}), 400

    try:
        result = SuiteReducer(model=model).fit_select(frame, budget=budget)
    except ValueError as e:
        # Raised when the data has only one class -- every test passed, or
        # every one failed -- so there is nothing to learn from.
        return jsonify({"error": str(e)}), 422

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
