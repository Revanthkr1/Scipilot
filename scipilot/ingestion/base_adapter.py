"""Adapter contract: every source format becomes a CrashCase, nothing else.

The physics models only ever see CrashCase objects, so adding a solver or file
format means writing one adapter and registering it; no model code changes.

Design choice: the brief lists read_geometry / read_mesh / read_field_data / ... as
separate public methods. Here they are internal steps of load(), because each
public call would re-open and re-parse the same file. Components a source does not
contain (materials, boundary conditions) are simply absent from the CrashCase and
recorded in its warnings, instead of being invented.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from scipilot.schemas.crash_case import CrashCase


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class CrashDataAdapter(ABC):
    name: ClassVar[str]
    version: ClassVar[str]

    @classmethod
    @abstractmethod
    def identify(cls, path: Path) -> bool:
        """Cheap check (no full parse): does this adapter handle this source?"""

    @abstractmethod
    def validate_source(self, path: Path) -> list[str]:
        """Return a list of problems; an empty list means load() should succeed."""

    @abstractmethod
    def inspect_metadata(self, path: Path) -> dict:
        """Describe what the source contains without building a CrashCase."""

    @abstractmethod
    def load(self, path: Path) -> CrashCase:
        """Parse the source into a validated CrashCase, or raise."""


_REGISTRY: list[type[CrashDataAdapter]] = []


def register(cls: type[CrashDataAdapter]) -> type[CrashDataAdapter]:
    if cls not in _REGISTRY:
        _REGISTRY.append(cls)
    return cls


def registered_adapters() -> list[type[CrashDataAdapter]]:
    return list(_REGISTRY)


def find_adapter(path: Path) -> type[CrashDataAdapter]:
    matches = [a for a in _REGISTRY if a.identify(Path(path))]
    if not matches:
        raise LookupError(f"no registered adapter recognises {path}")
    if len(matches) > 1:
        raise LookupError(f"ambiguous source {path}: {[a.name for a in matches]}")
    return matches[0]