"""Typed oriented cell models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from topocycle.exceptions import ComplexValidationError

CellId: TypeAlias = str | int


def normalize_id(value: CellId) -> str:
    """Normalize supported identifiers to stable strings."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"Cell IDs must be strings or integers, got {type(value).__name__}")
    return str(value)


@dataclass(frozen=True, slots=True)
class Node:
    """A graph node with domain-neutral metadata."""

    id: str | int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", normalize_id(self.id))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {"id": self.id, "metadata": dict(self.metadata)}


@dataclass(frozen=True, slots=True)
class OrientedEdge:
    """An edge oriented from ``source`` to ``target``."""

    source: str | int
    target: str | int
    id: str | int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        source = normalize_id(self.source)
        target = normalize_id(self.target)
        if source == target:
            raise ComplexValidationError(f"Self-loop edge {source!r} is not supported")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(
            self, "id", normalize_id(self.id) if self.id is not None else f"{source}->{target}"
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def key(self) -> tuple[str, str]:
        """Return the orientation-sensitive endpoint key."""
        return (str(self.source), str(self.target))

    @property
    def undirected_key(self) -> frozenset[str]:
        """Return an orientation-independent endpoint key."""
        return frozenset((str(self.source), str(self.target)))

    def reversed(self) -> OrientedEdge:
        """Return the same physical edge with opposite orientation."""
        return OrientedEdge(self.target, self.source, metadata=self.metadata)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class OrientedFace:
    """An oriented polygonal face described by a cyclic node boundary."""

    nodes: tuple[str | int, ...] | list[str | int]
    id: str | int | None = None
    orientation: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = tuple(normalize_id(node) for node in self.nodes)
        if len(nodes) < 3:
            raise ComplexValidationError("A face boundary must contain at least three nodes")
        if len(set(nodes)) != len(nodes):
            raise ComplexValidationError(f"Face boundary contains a repeated node: {nodes}")
        if self.orientation not in (-1, 1):
            raise ComplexValidationError("Face orientation must be +1 or -1")
        face_id = normalize_id(self.id) if self.id is not None else "face:" + "->".join(nodes)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "id", face_id)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def boundary(self) -> tuple[tuple[str, str], ...]:
        """Return the oriented edge traversal around the face."""
        nodes = tuple(str(node) for node in self.nodes)
        pairs = tuple((nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes)))
        if self.orientation == 1:
            return pairs
        return tuple((target, source) for source, target in reversed(pairs))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "id": self.id,
            "nodes": list(self.nodes),
            "orientation": self.orientation,
            "metadata": dict(self.metadata),
        }
