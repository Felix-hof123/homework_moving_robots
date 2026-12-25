"""Visibility-graph A* for the course environment's full-height cylinders."""

import heapq

import numpy as np


SAFETY_MARGIN = 0.2  # Same clearance as FlightEnvironment.is_collide.
POLYGON_SIDES = 24
VERTEX_BUFFER = 0.001  # Keep polygon edges strictly outside the safety margin.


def _visible_from(point, destinations, centers, radii_squared):
    """Test each closed segment against all expanded obstacle disks."""
    direction = destinations - point
    length_squared = np.einsum("ij,ij->i", direction, direction)
    offsets = centers - point
    projections = np.einsum("ij,kj->ik", direction, offsets)
    fraction = np.divide(
        projections,
        length_squared[:, None],
        out=np.zeros_like(projections),
        where=length_squared[:, None] > 0,
    )
    np.clip(fraction, 0.0, 1.0, out=fraction)
    separation = offsets - fraction[:, :, None] * direction[:, None, :]
    distance_squared = np.einsum("ijk,ijk->ij", separation, separation)
    return np.all(distance_squared > radii_squared, axis=1)


def _visibility_vertices(cylinders, radii, bounds):
    """Place candidate waypoints on polygons circumscribing the obstacle disks."""
    angles = 2 * np.pi * np.arange(POLYGON_SIDES) / POLYGON_SIDES
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    polygon_radius = (radii + VERTEX_BUFFER) / np.cos(np.pi / POLYGON_SIDES)
    vertices = (
        cylinders[:, None, :2] + polygon_radius[:, None, None] * unit_circle
    ).reshape(-1, 2)

    vertices = vertices[np.all((vertices >= 0) & (vertices <= bounds), axis=1)]
    offsets = vertices[:, None, :] - cylinders[None, :, :2]
    distance_squared = np.einsum("ijk,ijk->ij", offsets, offsets)
    return vertices[np.all(distance_squared > radii**2, axis=1)]


def _search(nodes, centers, radii_squared):
    """Find the shortest route in the graph, testing visibility on expansion."""
    heuristic = np.linalg.norm(nodes - nodes[1], axis=1)
    cost = np.full(len(nodes), np.inf)
    cost[0] = 0.0
    parent = np.full(len(nodes), -1, dtype=int)
    expanded = np.zeros(len(nodes), dtype=bool)
    queue = [(heuristic[0], 0)]

    while queue:
        _, current = heapq.heappop(queue)
        if expanded[current]:
            continue
        if current == 1:
            route = [current]
            while route[-1] != 0:
                route.append(parent[route[-1]])
            return nodes[route[::-1]]

        expanded[current] = True
        candidates = np.flatnonzero(~expanded)
        steps = np.linalg.norm(nodes[candidates] - nodes[current], axis=1)
        tentative_cost = cost[current] + steps
        improving = tentative_cost < cost[candidates]
        candidates = candidates[improving]
        tentative_cost = tentative_cost[improving]
        visible = _visible_from(
            nodes[current], nodes[candidates], centers, radii_squared
        )
        for neighbor, new_cost in zip(candidates[visible], tentative_cost[visible]):
            cost[neighbor] = new_cost
            parent[neighbor] = current
            heapq.heappush(queue, (new_cost + heuristic[neighbor], neighbor))

    raise RuntimeError("No collision-free route found in the visibility graph.")


def plan_path(env, start, goal):
    """Return an N-by-3 waypoint array from start to goal.

    A* minimizes planar length in the sampled visibility graph. Distributing
    altitude change by planar arc length also minimizes 3D length on that route.
    Cylinders are treated as full-height columns, as in the course environment.
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    for name, point in (("start", start), ("goal", goal)):
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"The {name} must be a finite 3D point.")
        if env.is_outside(point):
            raise ValueError(f"The {name} is outside the flight environment.")
        if env.is_collide(point, epsilon=SAFETY_MARGIN):
            raise ValueError(f"The {name} collides with an obstacle.")

    cylinders = env.cylinders
    centers = cylinders[:, :2]
    radii = cylinders[:, 3] + SAFETY_MARGIN
    radii_squared = radii**2
    if _visible_from(start[:2], goal[None, :2], centers, radii_squared)[0]:
        if np.array_equal(start, goal):
            return start[None, :]
        return np.vstack((start, goal))

    bounds = np.asarray(env.space_size[:2])
    vertices = _visibility_vertices(cylinders, radii, bounds)
    nodes = np.vstack((start[:2], goal[:2], vertices))
    route = _search(nodes, centers, radii_squared)
    segment_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
    distances = np.r_[0.0, np.cumsum(segment_lengths)]
    heights = start[2] + (goal[2] - start[2]) * (distances / distances[-1])
    path = np.column_stack((route, heights))
    path[0], path[-1] = start, goal
    return path
