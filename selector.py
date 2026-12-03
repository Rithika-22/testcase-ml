"""Model and selection logic, kept out of the web layer.

Separated from app.py so the logic can be tested without starting a server.
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REQUIRED_COLUMNS = [
    "test_id",
    "duration",
    "times_run",
    "times_failed",
    "last_result",
    "lines_covered",
]


class SuiteReducer:
    """Predicts which test cases are likely to fail, and selects those first.

    The target is the most recent run's outcome, predicted from the test's
    prior history. That makes it trainable from an ordinary CI export without
    needing anyone to label the data by hand.
    """

    def __init__(self, model="random_forest", random_state=42):
        self.model_name = model
        self.random_state = random_state

    # ---------------------------------------------------------------- features

    def _features(self, frame):
        """Build the feature matrix.

        What is NOT here matters most. The label is the most recent outcome,
        and `times_failed` includes that outcome -- so feeding in the raw
        count, or a failure rate computed from it, leaks the answer into the
        features. The model then scores near 1.0 and has learned nothing.

        Instead the history is rolled back by one run: prior_failures excludes
        the most recent result, and prior_failure_rate is computed over the
        runs before it.
        """
        f = pd.DataFrame(index=frame.index)

        duration = pd.to_numeric(frame["duration"], errors="coerce").fillna(0)
        times_run = pd.to_numeric(frame["times_run"], errors="coerce").fillna(0)
        times_failed = pd.to_numeric(frame["times_failed"], errors="coerce").fillna(0)
        covered = pd.to_numeric(frame["lines_covered"], errors="coerce").fillna(0)
        last_failed = self._last_failed(frame)

        # Roll the history back one run so the label is not inside a feature.
        prior_runs = (times_run - 1).clip(lower=0)
        prior_failures = (times_failed - last_failed).clip(lower=0)

        f["duration"] = duration
        f["lines_covered"] = covered
        f["prior_runs"] = prior_runs
        f["prior_failures"] = prior_failures
        f["prior_failure_rate"] = (
            prior_failures / prior_runs.replace(0, np.nan)).fillna(0)
        return f

    @staticmethod
    def _last_failed(frame):
        """1 where the most recent run failed, else 0."""
        return (frame["last_result"].astype(str).str.strip().str.lower()
                .isin(["fail", "failed", "0", "false"]).astype(int))

    def _labels(self, frame):
        """Did the most recent run fail?

        Deliberately not "has it ever failed": that question is answered
        outright by the times_failed column, so there would be nothing left
        to predict.
        """
        return self._last_failed(frame)

    # -------------------------------------------------------------------- model

    def _build(self):
        if self.model_name == "svm":
            # An SVM has no native probability output, but the suite has to be
            # ranked rather than only split in two. CalibratedClassifierCV
            # fits the probabilities; SVC(probability=True) does the same
            # thing internally but is deprecated from scikit-learn 1.9.
            return CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=self.random_state),
                ensemble=False)
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2,
            random_state=self.random_state, n_jobs=-1)

    def fit_select(self, frame, budget=0.5):
        X = self._features(frame)
        y = self._labels(frame)

        if y.nunique() < 2:
            raise ValueError(
                "every test case in this file has the same outcome, so there "
                "is nothing to learn -- the export needs both passing and "
                "failing history")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=self.random_state, stratify=y)

        # SVMs are distance-based, so unscaled features let duration (seconds)
        # dominate failure_rate (0 to 1). Random forests do not need this, but
        # scaling does them no harm, so the pipeline stays the same either way.
        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Failing tests are the minority and the ones that matter. Without
        # resampling the model can score well by predicting "passes" for
        # everything and never flag a real failure.
        resampled = False
        minority = int(y_train.value_counts().min())
        if minority >= 6:
            k = min(5, minority - 1)
            X_train_s, y_train = SMOTE(
                random_state=self.random_state, k_neighbors=k
            ).fit_resample(X_train_s, y_train)
            resampled = True

        model = self._build().fit(X_train_s, y_train)

        predicted = model.predict(X_test_s)
        metrics = {
            # Recall matters more than precision here: a missed failing test
            # is a bug reaching production, while a needlessly run passing
            # test only costs a little time.
            "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 3),
            "precision": round(float(precision_score(y_test, predicted,
                                                     zero_division=0)), 3),
            "test_set_size": int(len(y_test)),
            "smote_applied": resampled,
        }

        # Rank the whole suite by predicted failure probability, then keep the
        # budget fraction. Ranking rather than thresholding means the caller
        # decides how much suite they can afford to run.
        probabilities = model.predict_proba(scaler.transform(X))[:, 1]
        ranked = frame.assign(failure_probability=probabilities.round(4))
        ranked = ranked.sort_values("failure_probability", ascending=False)

        keep_n = max(1, int(round(len(ranked) * budget)))
        selected = ranked.head(keep_n)

        total_duration = float(X["duration"].sum())
        kept_duration = float(
            pd.to_numeric(selected["duration"], errors="coerce").fillna(0).sum())

        return {
            "model": self.model_name,
            "metrics": metrics,
            "suite": {
                "total_cases": int(len(ranked)),
                "selected_cases": int(keep_n),
                "reduction_percent": round(100 * (1 - keep_n / len(ranked)), 1),
                "total_runtime_seconds": round(total_duration, 1),
                "selected_runtime_seconds": round(kept_duration, 1),
                "runtime_saved_percent": (
                    round(100 * (1 - kept_duration / total_duration), 1)
                    if total_duration else 0.0),
            },
            "selected": [
                {"test_id": str(r.test_id),
                 "failure_probability": float(r.failure_probability),
                 "duration": float(pd.to_numeric(r.duration, errors="coerce") or 0)}
                for r in selected.itertuples()
            ],
        }
