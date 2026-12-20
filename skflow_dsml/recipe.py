"""Allowlisted dataflow graph for portable, executable recipes."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter

Graph = dict[str, list[str]]


def recipe(num: list[str], cat: list[str], text: str | None) -> Graph:
    """Build a feature-join-model DAG. O(V+E) time and space."""
    graph: Graph = {
        name: []
        for name, enabled in (("num", num), ("cat", cat), ("text", text))
        if enabled
    }
    graph["join"] = list(graph)
    graph["estimator"] = ["join"]
    return graph


def compile_graph(graph: Graph, expected: Graph) -> tuple[str, ...]:
    """Validate nodes and dependencies before scheduling. O(V+E) time and space."""
    if (
        not isinstance(graph, dict)
        or set(graph) != set(expected)
        or any(
            not isinstance(deps, list) or not all(isinstance(x, str) for x in deps)
            for deps in graph.values()
        )
    ):
        raise ValueError("Invalid recipe nodes")
    try:
        order = tuple(TopologicalSorter({k: graph[k] for k in expected}).static_order())
    except CycleError as exc:
        raise ValueError("Cyclic recipe") from exc
    if graph != expected:
        raise ValueError("Invalid recipe dependencies")
    return order
