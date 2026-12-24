"""Record matches that land close to the threshold, to tune it from real traffic.

Matches just below the threshold show savings you missed; matches just above it are
where wrong answers come from. :class:`BorderlineLog` writes both to a CSV file::

    from semcache import BorderlineLog, SemanticCache

    cache = SemanticCache(borderline_log=BorderlineLog("borderline.csv"))

Fill in the ``same`` column (yes/no) for some rows, then calibrate on them::

    result = calibrate(cache.embedder, load_pairs("borderline.csv"))

The file contains your users' questions, so nothing is logged unless you ask for it.
"""

from __future__ import annotations

import csv
import io
import os
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

__all__ = ["BorderlineLog", "BorderlineMatch"]

COLUMNS = ("a", "b", "same", "similarity", "threshold", "served", "namespace", "model")

# Spreadsheets run cells starting with these as formulas, and prompts are user input.
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def escape_cell(text: str) -> str:
    """Put ``'`` before text a spreadsheet would run as a formula."""
    # Text that already looks escaped gets another ' so that unescaping restores it.
    return f"'{text}" if text.lstrip("'").startswith(_FORMULA_START) else text


def unescape_cell(text: str) -> str:
    """Undo :func:`escape_cell`."""
    if text.startswith("'") and text.lstrip("'").startswith(_FORMULA_START):
        return text[1:]
    return text


@dataclass(frozen=True)
class BorderlineMatch:
    """A lookup whose closest saved question scored near the threshold."""

    prompt: str  # the new question
    saved_prompt: str  # the closest question in the cache
    similarity: float
    threshold: float
    served: bool  # whether the saved answer was returned
    namespace: str
    model: str | None = None


class BorderlineLog:
    """Append borderline matches to a CSV file; pass it as ``borderline_log=``.

    Args:
        path: the CSV file. Created on the first match, readable only by its owner
            where the system supports that. An existing log is continued.
        margin: how far from the threshold still counts, on both sides.
        max_rows: stop logging at this many rows, so the file can't grow forever.

    Each pair of questions is logged once per namespace. If the file can't be written,
    a warning is issued once and lookups carry on.
    """

    def __init__(self, path: str | Path, *, margin: float = 0.1, max_rows: int = 10_000) -> None:
        if not 0.0 < margin <= 1.0:
            raise ValueError("margin must be in (0, 1]")
        if max_rows < 1:
            raise ValueError("max_rows must be at least 1")
        self.path = Path(path)
        self.margin = margin
        self.max_rows = max_rows
        self._lock = threading.Lock()
        self._warned = False
        self._seen: set[tuple[str, str, str]] = set()
        self._rows = 0
        self._read_existing()

    def _read_existing(self) -> None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with open(self.path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError(f"{self.path} exists and is not a borderline log")
            for row in reader:
                self._rows += 1
                self._seen.add(
                    (
                        unescape_cell(row["a"]),
                        unescape_cell(row["b"]),
                        unescape_cell(row["namespace"] or ""),
                    )
                )

    def __len__(self) -> int:
        """Rows in the log."""
        return self._rows

    def record(self, match: BorderlineMatch) -> bool:
        """Log ``match`` if it is near the threshold. Returns whether a row was written."""
        if abs(match.similarity - match.threshold) > self.margin:
            return False
        key = (match.prompt, match.saved_prompt, match.namespace)
        with self._lock:
            if self._rows >= self.max_rows or key in self._seen:
                return False
            try:
                self._append(match)
            except (OSError, UnicodeError) as exc:
                if not self._warned:
                    self._warned = True
                    warnings.warn(f"cannot write borderline log: {exc}", stacklevel=2)
                return False
            self._seen.add(key)
            self._rows += 1
            return True

    def _append(self, match: BorderlineMatch) -> None:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with open(fd, "ab") as fh:
            if os.fstat(fh.fileno()).st_size == 0:
                writer.writerow(COLUMNS)
            writer.writerow(
                (
                    escape_cell(match.prompt),
                    escape_cell(match.saved_prompt),
                    "",
                    f"{match.similarity:.4f}",
                    f"{match.threshold:.4f}",
                    "yes" if match.served else "no",
                    escape_cell(match.namespace),
                    escape_cell(match.model or ""),
                )
            )
            fh.write(buffer.getvalue().encode("utf-8"))
