"""Consistent local SQLite read copies for the complete owner universe."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import tempfile
import time

from infrastructure.storage.report_evidence import STORE_NAME
from .research_progress import progress


@contextmanager
def local_report_directory(directory):
    directory = Path(directory)
    database = directory / STORE_NAME
    if not database.is_file() or database.with_name(STORE_NAME + ".nodes").exists():
        yield directory
        return
    # SQLite's online backup includes committed WAL pages and gives this owner
    # one consistent view. Native node/report hashes and source checks still run.
    with tempfile.TemporaryDirectory(prefix="aistock-report-read-") as temporary:
        progress("COPY_REPORTS")
        last = time.monotonic()
        def copied_pages(status, remaining, total):
            nonlocal last
            if remaining == 0 or time.monotonic() - last >= 10:
                progress("COPY_REPORTS", total - remaining, total)
                last = time.monotonic()
        target = Path(temporary) / STORE_NAME
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(target) as copied:
                source.backup(copied, pages=1024, progress=copied_pages)
        target.chmod(0o400)
        yield Path(temporary)
