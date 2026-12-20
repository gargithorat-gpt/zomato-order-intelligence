"""Run the whole project in order from a fresh clone and write docs/verification_log.md from the real outputs.

Run from the repository root:  PYTHONPATH=. python scripts/reproduce_all.py
Each step is a separate process (exactly the commands listed in the README). The Docker section is taken from
docs/docker_evidence.md, which you fill in by hand after running the docker commands (see the README).
"""
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime

import pandas as pd

ENV = dict(os.environ, PYTHONPATH=".")
PY = sys.executable
STEPS = [
    ("Generate data", [PY, "data/generate_data.py"], None),
    ("Part A", [PY, "scripts/partA_clean_and_audit.py"], None),
    ("Part B Stage 1 (ETA)", [PY, "scripts/partB_eta_model.py"], 12),
    ("Part B Stage 2 (cancel risk)", [PY, "scripts/partB_cancel_risk.py"], None),
    ("Part B Stage 3 (neural challenger)", [PY, "scripts/partB_neural_challenger.py"], 8),
    ("Part C", [PY, "scripts/partC_customer_intelligence.py"], None),
    ("Part D index", [PY, "scripts/partD_build_index.py"], None),
    ("Part D assistant", [PY, "scripts/partD_support_assistant.py"], None),
    ("Part E API checks", [PY, "tests/api_checks.py"], None),
    ("Part E release gates (passing run)", [PY, "mlops/pipeline_gates.py"], None),
    ("Part E drift", [PY, "mlops/drift.py"], None),
    ("Part E report, load test and log lines", [PY, "scripts/partE_serving_and_responsible_ai.py"], None),
]
NOISE = ("warn", "Could not resolve the revision", "Loading weights", "it/s]", "Batches:")


def run(cmd):
    t0 = time.time()
    p = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if not any(n.lower() in l.lower() for n in NOISE))
    return p.returncode, out.strip(), time.time() - t0


def short(cmd):
    return "PYTHONPATH=. python " + " ".join(cmd[1:])


log = [f"# Verification log\n",
       f"Written by `scripts/reproduce_all.py` on {datetime.now():%Y-%m-%d %H:%M} from a run on "
       f"{platform.system()} {platform.machine()}, Python {platform.python_version()}. Every block below is the real "
       "output of the command above it. Repeated warnings from third-party libraries are filtered out.\n"]
failed = []
for title, cmd, tail in STEPS:
    code, out, secs = run(cmd)
    print(f"[{'ok' if code == 0 else 'FAILED'}] {title} ({secs:.0f}s)")
    if code != 0:
        failed.append(title)
    lines = out.splitlines()
    shown = lines if tail is None else lines[:2] + ["..."] + lines[-tail:]
    log.append(f"## {title}\n\n```\n$ {short(cmd)}\n" + "\n".join(shown) + f"\n[exit status {code}, {secs:.0f} s]\n```\n")

# deliberately failing gate run: a copy of the training data whose distance_km column is constant
with tempfile.TemporaryDirectory() as tmp:
    broken = os.path.join(tmp, "train_constant_distance.csv")
    df = pd.read_csv("data/train.csv")
    df["distance_km"] = 3.0
    df.to_csv(broken, index=False)
    code, out, secs = run([PY, "mlops/pipeline_gates.py", "--train", broken])
    print(f"[{'expected failure' if code != 0 else 'UNEXPECTED PASS'}] gates on broken data (exit {code})")
    if code == 0:
        failed.append("deliberately failing gate run passed")
    log.append("## Part E release gates (deliberately failing run)\n\nA copy of `data/train.csv` with `distance_km` set to "
               "3.0 in every row (a constant feature):\n\n```\n$ PYTHONPATH=. python mlops/pipeline_gates.py --train "
               f"/tmp/train_constant_distance.csv\n{out}\n[exit status {code}]\n```\n")

log.append("## Docker\n")
if os.path.exists("docs/docker_evidence.md"):
    log.append(open("docs/docker_evidence.md").read())
else:
    log.append("*Docker evidence not yet added: see the README section 'Docker'.*\n")

with open("docs/verification_log.md", "w") as f:
    f.write("\n".join(log))
print("wrote docs/verification_log.md")
if failed:
    print("FAILED STEPS:", failed)
    sys.exit(1)
