"""Generate a sample CSV so the service can be tried without real CI data.

    python make_sample_data.py          # writes sample_tests.csv
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 400

# Most tests are stable; a minority are flaky or genuinely catch regressions.
times_run = rng.integers(20, 300, N)
is_fragile = rng.random(N) < 0.18
failure_rate = np.where(is_fragile, rng.uniform(0.05, 0.4, N), 0.0)
times_failed = (times_run * failure_rate).astype(int)

frame = pd.DataFrame({
    "test_id": [f"TC-{i:04d}" for i in range(1, N + 1)],
    "duration": rng.uniform(0.2, 45.0, N).round(2),
    "times_run": times_run,
    "times_failed": times_failed,
    "last_result": np.where(rng.random(N) < failure_rate, "fail", "pass"),
    "lines_covered": rng.integers(5, 2000, N),
})

frame.to_csv("sample_tests.csv", index=False)
print(f"wrote sample_tests.csv  ({len(frame)} rows, "
      f"{int((frame.times_failed > 0).sum())} with failure history)")
