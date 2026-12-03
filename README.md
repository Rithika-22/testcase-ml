# testcase-ml

Predicts which test cases are most likely to fail and selects those first, so
a regression suite can be cut down without losing much fault detection.

Front end: [testcase-reduction](https://github.com/Rithika-22/testcase-reduction)

## How it works

A CI export gives each test case its duration, how often it has run, how often
it failed, its most recent result and how many lines it covers. The service
trains a classifier on that history, ranks the whole suite by predicted
failure probability, and returns the top slice.

Random Forest by default; SVM optionally. Failing tests are the minority class,
so SMOTE resamples the training set -- without it a model can look accurate
while never flagging a real failure.

## Running it

```bash
pip install -r requirements.txt
python app.py
```

```bash
python make_sample_data.py      # writes sample_tests.csv, 400 rows

curl -X POST http://localhost:5000/api/select \
  -F file=@sample_tests.csv -F model=random_forest -F budget=0.3
```

`budget` is the fraction of the suite to keep.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | liveness |
| `GET` | `/api/schema` | the columns an upload needs |
| `POST` | `/api/select` | upload a CSV, get the selected subset |

## Tests

```bash
python -m pytest -q
```

Seven tests covering the selected fraction, ranking order, both models, missing
values, and the single-class case.

## Design notes

**The label is the most recent outcome, not "has it ever failed".** This is the
thing worth understanding here. `times_failed` is a feature, so labelling on
`times_failed > 0` lets the model read the answer straight out of its input --
it scored a perfect 1.0 recall and had learned nothing. The history is now
rolled back one run: `prior_failures` excludes the outcome being predicted.

On the sample data Random Forest gets around 0.57 recall and 0.36 precision.
Those numbers are low but real; the 1.0 was not.

**Recall matters more than precision.** A missed failing test is a bug reaching
production; an unnecessary passing test costs a few seconds.

**Features are scaled.** The SVM is distance-based, so unscaled duration (in
seconds) would swamp a failure rate between 0 and 1.

**SMOTE only runs when the minority class is large enough** to have neighbours
to interpolate between -- below that it is skipped rather than crashing.

**The suite is ranked, not thresholded.** The caller picks how much of the
suite they can afford to run, instead of the model deciding for them.

## Still to do

- Persist a trained model rather than retraining per request
- Report which features mattered
- Accept a JUnit XML export as well as CSV
