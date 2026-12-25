"""A SQLite database that outlives the container it runs in.

SQLite needs real file locks, which a network volume does not give. So the deployed API keeps its database on the
container's own disk and copies it to the volume after every change: SQLite's backup makes a consistent copy even
while requests are reading, and the copy replaces the old one in a single step. A new container starts from that
copy. This holds for one container at a time, which is how the API is deployed (services/api/modal_app.py).
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Callable


class SnapshotStore:
    def __init__(self, local: str | Path, remote: str | Path, commit: Callable[[], None] = lambda: None):
        self.local, self.remote, self.commit = Path(local), Path(remote), commit
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"sqlite:///{self.local.as_posix()}"

    def restore(self) -> bool:
        """Copy the saved database to the local disk. False when there is none yet."""
        self.local.parent.mkdir(parents=True, exist_ok=True)
        if not self.remote.exists():
            return False
        shutil.copyfile(self.remote, self.local)
        return True

    def save(self) -> None:
        with self._lock:
            copy = self.local.with_suffix(".copy")
            copy.unlink(missing_ok=True)
            with closing(sqlite3.connect(self.local)) as src, closing(sqlite3.connect(copy)) as dst:
                src.backup(dst)
            self.remote.parent.mkdir(parents=True, exist_ok=True)
            part = self.remote.with_suffix(".part")
            shutil.copyfile(copy, part)
            os.replace(part, self.remote)
            copy.unlink(missing_ok=True)
            self.commit()
