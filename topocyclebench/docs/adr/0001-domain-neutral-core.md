# ADR 0001: Domain-neutral core with adapter-owned semantics

Status: accepted (2026-07-22)

## Context

Cyclic coordination appears in robotics, oscillator networks, biological rhythms, communication systems, and flows. Embedding leg names, contacts, or simulator assumptions in topology code would make algorithms hard to reuse and benchmark honestly.

## Decision

The core models only oriented nodes, edges, faces, edge signals, observation masks, snapshots, and sequences. Domain adapters translate phases, contacts, or other events into these models and keep their semantics as metadata. Descriptors consume public core objects. Benchmark scenarios produce `AdapterOutput` and reporting never imports private adapter details.

Numerical bases are treated as non-unique. Alignment is explicit, and a dimension change makes full coordinate comparison undefined. Missing values always use a named policy.

## Consequences

The same decomposition and benchmark APIs work across domains. Domain authors must define signal and topology semantics carefully. Some convenient implicit fallbacks are rejected in favor of auditable undefined results. Quadruped-specific experiments remain reproducible without making the package a robot-control or simulator dependency.

