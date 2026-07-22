"""Oriented two-dimensional cell-complex model."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from topocycle.exceptions import ComplexValidationError
from topocycle.models.cells import CellId, Node, OrientedEdge, OrientedFace, normalize_id


@dataclass(init=False)
class CellComplex:
    """A finite oriented graph with optional filled polygonal faces.

    Convenience tuple/list inputs are accepted so the public API remains compact.
    Every edge orientation is explicit through its endpoint order and every face
    orientation through its cyclic node order plus optional orientation sign.
    """

    nodes: tuple[Node, ...]
    edges: tuple[OrientedEdge, ...]
    faces: tuple[OrientedFace, ...]
    metadata: dict[str, Any]

    def __init__(
        self,
        nodes: Iterable[Node | CellId],
        edges: Iterable[OrientedEdge | Sequence[CellId]],
        faces: Iterable[OrientedFace | Sequence[CellId]] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.nodes = tuple(node if isinstance(node, Node) else Node(node) for node in nodes)
        self.edges = tuple(self._coerce_edge(edge) for edge in edges)
        self.faces = tuple(self._coerce_face(face) for face in faces)
        self.metadata = dict(metadata or {})
        self.validate_cells()

    @staticmethod
    def _coerce_edge(edge: OrientedEdge | Sequence[CellId]) -> OrientedEdge:
        if isinstance(edge, OrientedEdge):
            return edge
        if len(edge) != 2:
            raise ComplexValidationError(f"Edge tuples require two endpoints, got {edge!r}")
        return OrientedEdge(edge[0], edge[1])

    @staticmethod
    def _coerce_face(face: OrientedFace | Sequence[CellId]) -> OrientedFace:
        return face if isinstance(face, OrientedFace) else OrientedFace(tuple(face))

    def validate_cells(self) -> None:
        """Validate identifiers, endpoints, and complete face boundaries."""
        node_ids = self.node_ids
        if len(set(node_ids)) != len(node_ids):
            raise ComplexValidationError("Node IDs must be unique after normalization")
        node_set = set(node_ids)
        seen_edges: set[frozenset[str]] = set()
        edge_ids: set[str] = set()
        for edge in self.edges:
            if edge.source not in node_set or edge.target not in node_set:
                raise ComplexValidationError(
                    f"Edge {edge.id!r} references unknown endpoint(s) {edge.source!r}, {edge.target!r}"
                )
            if edge.undirected_key in seen_edges:
                raise ComplexValidationError(
                    f"Duplicate physical edge between {edge.source!r} and {edge.target!r}"
                )
            if str(edge.id) in edge_ids:
                raise ComplexValidationError(f"Duplicate edge ID {edge.id!r}")
            seen_edges.add(edge.undirected_key)
            edge_ids.add(str(edge.id))
        face_ids: set[str] = set()
        for face in self.faces:
            unknown = set(face.nodes) - node_set
            if unknown:
                raise ComplexValidationError(
                    f"Face {face.id!r} references unknown nodes {sorted(unknown)}"
                )
            missing = [pair for pair in face.boundary if frozenset(pair) not in seen_edges]
            if missing:
                raise ComplexValidationError(
                    f"Face {face.id!r} has boundary segments with no corresponding edge: {missing}"
                )
            if str(face.id) in face_ids:
                raise ComplexValidationError(f"Duplicate face ID {face.id!r}")
            face_ids.add(str(face.id))

    @property
    def node_ids(self) -> tuple[str, ...]:
        """Normalized node IDs in matrix order."""
        return tuple(str(node.id) for node in self.nodes)

    @property
    def edge_ids(self) -> tuple[str, ...]:
        """Normalized edge IDs in matrix order."""
        return tuple(str(edge.id) for edge in self.edges)

    @property
    def face_ids(self) -> tuple[str, ...]:
        """Normalized face IDs in matrix order."""
        return tuple(str(face.id) for face in self.faces)

    @property
    def edge_index(self) -> dict[tuple[str, str], int]:
        """Map oriented endpoint pairs to matrix rows."""
        return {edge.key: index for index, edge in enumerate(self.edges)}

    @property
    def topology_key(self) -> str:
        """Stable hash suitable for caching repeated topology modes."""
        payload = {
            "nodes": list(self.node_ids),
            "edges": [list(edge.key) for edge in self.edges],
            "faces": [face.to_dict() | {"metadata": {}} for face in self.faces],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
            "faces": [face.to_dict() for face in self.faces],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CellComplex:
        """Construct a complex from :meth:`to_dict` output or concise mappings."""
        nodes = [
            Node(item["id"], item.get("metadata", {})) if isinstance(item, Mapping) else Node(item)
            for item in value.get("nodes", [])
        ]
        edges = [
            OrientedEdge(item["source"], item["target"], item.get("id"), item.get("metadata", {}))
            if isinstance(item, Mapping)
            else OrientedEdge(item[0], item[1])
            for item in value.get("edges", [])
        ]
        faces = [
            OrientedFace(
                tuple(item["nodes"]),
                item.get("id"),
                int(item.get("orientation", 1)),
                item.get("metadata", {}),
            )
            if isinstance(item, Mapping)
            else OrientedFace(tuple(item))
            for item in value.get("faces", [])
        ]
        return cls(nodes, edges, faces, value.get("metadata", {}))

    def with_faces(self, faces: Iterable[OrientedFace | Sequence[CellId]]) -> CellComplex:
        """Return a copy with a new active face set."""
        return CellComplex(self.nodes, self.edges, faces, self.metadata)

    def subcomplex(
        self,
        *,
        active_nodes: Iterable[CellId] | None = None,
        active_edges: Iterable[str | tuple[CellId, CellId]] | None = None,
        active_faces: Iterable[str] | None = None,
    ) -> CellComplex:
        """Return the requested valid active subcomplex.

        Faces whose boundary is no longer complete are removed automatically.
        """
        node_set = set(self.node_ids if active_nodes is None else map(normalize_id, active_nodes))
        selected_nodes = [node for node in self.nodes if node.id in node_set]
        edge_tokens = (
            None
            if active_edges is None
            else set(
                str(value) if not isinstance(value, tuple) else "|".join(map(normalize_id, value))
                for value in active_edges
            )
        )
        selected_edges = []
        for edge in self.edges:
            pair_tokens = {"|".join(edge.key), "|".join(reversed(edge.key))}
            requested = (
                edge_tokens is None
                or str(edge.id) in edge_tokens
                or bool(pair_tokens & edge_tokens)
            )
            if requested and edge.source in node_set and edge.target in node_set:
                selected_edges.append(edge)
        selected_edge_keys = {edge.undirected_key for edge in selected_edges}
        face_set = None if active_faces is None else set(map(str, active_faces))
        selected_faces = [
            face
            for face in self.faces
            if (face_set is None or str(face.id) in face_set)
            and set(face.nodes) <= node_set
            and all(frozenset(pair) in selected_edge_keys for pair in face.boundary)
        ]
        return CellComplex(selected_nodes, selected_edges, selected_faces, self.metadata)
