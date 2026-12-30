"""Read a complete Git tree, without consulting uncommitted worktree files."""
from __future__ import annotations

from functools import lru_cache
from pathlib import PurePosixPath
import subprocess


def git(root, *args, input_data=None):
    return subprocess.check_output(["git", *args], cwd=root, input=input_data)


@lru_cache(maxsize=512)
def blob(root, oid):
    return git(root, "cat-file", "blob", oid)


class Tree:
    def __init__(self, root, revision):
        self.root = root
        self.revision = revision
        self.entries = {}
        for row in git(root, "ls-tree", "-rz", revision).split(b"\0"):
            if row:
                meta, path = row.decode().split("\t", 1)
                mode, _, oid = meta.split()
                self.entries[path] = (mode, oid)

    def plain(self, path):
        p = PurePosixPath(path)
        return (not p.is_absolute() and ".." not in p.parts and str(p) == path
                and self.entries.get(path, ("",))[0] in ("100644", "100755"))

    def read(self, path):
        if not self.plain(path):
            raise ValueError(f"expected a plain file at {self.revision}: {path}")
        return blob(self.root, self.entries[path][1])

    def products(self):
        empty = git(self.root, "hash-object", "--stdin", input_data=b"").decode().strip()
        return {p for p, entry in self.entries.items()
                if (p.startswith(("src/", "applications/", "cmake/")) or p == "CMakeLists.txt")
                and not (p.endswith("/.gitkeep") and entry == ("100644", empty))}
