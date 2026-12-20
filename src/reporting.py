"""Tiny helpers for writing Markdown reports (no extra dependency such as tabulate)."""
import os

import numpy as np
import pandas as pd


def _fmt(v, digits):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and abs(v) < 10 ** (-digits):
            return f"{v:.3e}"
        return f"{v:,.{digits}f}"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df, digits=4, index=False):
    """Return a DataFrame (or list of dicts) as a GitHub Markdown table."""
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    id_cols = [c.endswith("_id") or c == "id" for c in cols]
    for row in df.itertuples(index=False):
        cells = [str(v) if is_id else _fmt(v, digits) for v, is_id in zip(row, id_cols)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Report:
    """Collects Markdown sections and writes them to one file."""

    def __init__(self, path, title):
        self.path = path
        self.parts = [f"# {title}\n"]

    def h(self, text, level=2):
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text):
        self.parts.append(text.strip() + "\n")

    def table(self, df, digits=4, index=False):
        self.parts.append(md_table(df, digits, index) + "\n")

    def code(self, text, lang=""):
        self.parts.append(f"```{lang}\n{text.rstrip()}\n```\n")

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            f.write("\n".join(self.parts))
        print(f"wrote {self.path}")
