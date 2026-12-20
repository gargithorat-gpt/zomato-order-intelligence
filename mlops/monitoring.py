"""Structured prediction logging and in-process metrics (counter, gauge, latency distribution).

Every prediction request writes ONE JSON line to logs/predictions.jsonl with: timestamp, model version, endpoint,
prediction, a confidence value and latency in ms. It never stores the raw request body, personal data or any key.
"""
import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")


class Metrics:
    def __init__(self, window=100):
        self.lock = threading.Lock()
        self.total_predictions = 0          # counter
        self.total_errors = 0               # counter
        self.recent_flags = deque(maxlen=window)   # feeds the gauge
        self.latencies_ms = []              # latency distribution

    def record(self, latency_ms, flag=None):
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flag is not None:
                self.recent_flags.append(int(flag))

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share_last_100(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        a = np.array(self.latencies_ms)
        return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share_last_100(), "latency_ms": self.latency_percentiles()}


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """Append one JSON line. Only these six fields are written, never request content."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(line) + "\n")
    return line


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self.t0) * 1000
