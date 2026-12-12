"""Small, dataset-independent integrity helpers for ML workflows.

This module contains no dataset-specific schema or evaluation assumptions.
"""
import hashlib
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    """Return the SHA-256 hex digest of a file without loading it all into RAM."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()
