"""Minimum-jerk quintic splines with continuous collision checks."""

import numpy as np

from path_planner import SAFETY_MARGIN


def _minimum_jerk(points, durations, max_speed):
    """Solve for shared knot velocities and accelerations, with rest endpoints."""
    # For a quintic Bezier curve jerk is 60/T^3 times a quadratic Bezier
    # curve of third control-point differences. Integrate its squared norm
    # exactly using the Gram matrix of the quadratic Bernstein basis.
    gram = np.array([[6, 3, 1], [3, 4, 3], [1, 3, 6]]) / 30
    weights = np.linalg.cholesky(gram).T
    count = len(points)
    matrix = np.zeros((3 * (count - 1), 2 * count))
    target = np.zeros((len(matrix), 3))
    for i, duration in enumerate(durations):
        # Columns multiply v_i, a_i, v_{i+1}, a_{i+1}, respectively.
        v = duration / 5
        a = duration**2 / 20
        basis = np.array([
            [0, 0, 0, 0], [v, 0, 0, 0], [2*v, a, 0, 0],
            [0, 0, -2*v, a], [0, 0, -v, 0], [0, 0, 0, 0],
        ])
        rows = slice(3*i, 3*i + 3)
        factor = weights / duration**2.5
        matrix[rows, 2*i:2*i+4] = factor @ np.diff(basis, n=3, axis=0)
        delta = points[i+1] - points[i]
        target[rows] = -factor @ np.array([delta, -2*delta, delta])

    derivatives = np.zeros((2 * count, 3))
    free = np.ones(2 * count, dtype=bool)
    free[:2] = free[-2:] = False
    # A symmetric reversal can make the unconstrained optimum stop. Pin a
    # small through-velocity at such knots and re-optimize all free variables.
    while np.any(free):
        derivatives[free] = np.linalg.lstsq(matrix[:, free], target, rcond=None)[0]
        speeds = np.linalg.norm(derivatives[::2], axis=1)
        stalled = np.flatnonzero(free[::2] & (speeds < 1e-6 * max_speed))
        if not len(stalled):
            break
        for i in stalled:
            incoming = (points[i] - points[i-1]) / durations[i-1]
            outgoing = (points[i+1] - points[i]) / durations[i]
            tangent = incoming + outgoing
            if np.linalg.norm(tangent) < 1e-6 * max_speed:
                axis = np.eye(3)[np.argmin(np.abs(incoming))]
                tangent = np.cross(incoming, axis)
            prescribed = 0.05 * max_speed * tangent / np.linalg.norm(tangent)
            derivatives[2*i] = prescribed
            free[2*i] = False
            target -= matrix[:, 2*i, None] * prescribed
    velocity = derivatives[::2]
    acceleration = derivatives[1::2]
    t = durations[:, None]
    left = points[:-1]
    right = points[1:]
    return np.stack([
        left,
        left + t * velocity[:-1] / 5,
        left + 2*t * velocity[:-1] / 5 + t**2 * acceleration[:-1] / 20,
        right - 2*t * velocity[1:] / 5 + t**2 * acceleration[1:] / 20,
        right - t * velocity[1:] / 5,
        right,
    ], axis=1)


def _split(controls):
    """Bisect Bezier curves with de Casteljau's algorithm."""
    left, right = [controls[..., 0, :]], [controls[..., -1, :]]
    while controls.shape[-2] > 1:
        controls = (controls[..., :-1, :] + controls[..., 1:, :]) / 2
        left.append(controls[..., 0, :])
        right.append(controls[..., -1, :])
    return np.stack(left, axis=-2), np.stack(right[::-1], axis=-2)


def _safe(controls, env, depth=0):
    """Certify the whole curve by convex hulls, subdividing uncertain spans."""
    if any(env.is_outside(p) or env.is_collide(p, SAFETY_MARGIN)
           for p in controls[[0, -1]]):
        return False
    centers = env.cylinders[:, :2]
    radii = env.cylinders[:, 3] + SAFETY_MARGIN
    # Separate the control polygon from each disk along the direction
    # from the disk center to its closest point on the chord.
    xy = controls[:, :2]
    chord = xy[-1] - xy[0]
    length_squared = np.dot(chord, chord)
    offsets = xy[0] - centers
    if length_squared:
        fraction = np.clip(-np.sum(offsets * chord, axis=1) / length_squared, 0, 1)
        offsets = offsets + fraction[:, None] * chord
    projections = np.einsum("ijk,jk->ij", xy[:, None] - centers, offsets)
    if (np.all(projections > radii * np.linalg.norm(offsets, axis=1))
            and np.all(controls >= 0) and np.all(controls <= env.space_size)):
        return True
    if depth >= 12:
        return False
    return all(_safe(part, env, depth + 1) for part in _split(controls))


def _fit_safe_spline(points, env, max_speed):
    # Extra interpolation points pull unsafe curves back toward the checked
    # polyline. Keep original knot indices so callers see only their waypoints.
    indices = np.arange(len(points))
    for attempt in range(13):
        durations = np.linalg.norm(np.diff(points, axis=0), axis=1) / max_speed
        controls = _minimum_jerk(points, durations, max_speed)
        unsafe = [] if env is None else [
            i for i, segment in enumerate(controls) if not _safe(segment, env)
        ]
        if not unsafe:
            return controls, durations, indices
        if attempt == 12 or len(points) + len(unsafe) > 256:
            raise ValueError("Could not certify a safe minimum-jerk trajectory.")
        insert_at = np.asarray(unsafe) + 1
        midpoints = (points[insert_at - 1] + points[insert_at]) / 2
        indices += np.searchsorted(insert_at, indices, side="right")
        points = np.insert(points, insert_at, midpoints, axis=0)


def generate_trajectory(path, max_speed=1.0, sample_interval=0.05, *, env=None):
    """Return times, positions and original waypoint times. Pass env for avoidance."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) == 0:
        raise ValueError("The path must be a nonempty N-by-3 array.")
    if not np.all(np.isfinite(path)):
        raise ValueError("The path must contain only finite coordinates.")
    if not np.isfinite(max_speed) or max_speed <= 0:
        raise ValueError("Maximum speed must be positive and finite.")
    if not np.isfinite(sample_interval) or sample_interval <= 0:
        raise ValueError("The sample interval must be positive and finite.")
    distinct = np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]
    points = path[distinct]
    if env is not None and any(env.is_outside(p) or env.is_collide(p, SAFETY_MARGIN)
                               for p in points):
        raise ValueError("A waypoint is outside the safe flight region.")
    if len(points) == 1:
        return np.zeros(1), points, np.zeros(len(path))

    controls, durations, indices = _fit_safe_spline(points, env, max_speed)
    # Velocity lies in the convex hull of the derivative control points.
    # Subdivision tightens this upper bound before uniform time scaling.
    velocity = 5 * np.diff(controls, axis=1) / durations[:, None, None]
    for _ in range(4):
        velocity = np.concatenate(_split(velocity), axis=0)
    durations *= np.max(np.linalg.norm(velocity, axis=2)) / max_speed
    speeds = 5 * np.linalg.norm(controls[1:, 1] - controls[1:, 0], axis=1) / durations[1:]
    if np.any(speeds < 1e-8 * max_speed):
        raise ValueError("The minimum-jerk solution stops at an interior knot.")

    knots = np.r_[0.0, np.cumsum(durations)]
    waypoint_times = knots[indices][np.cumsum(distinct) - 1]
    times, positions = [], []
    for i, duration in enumerate(durations):
        count = max(2, int(np.ceil(duration / sample_interval)))
        u = np.arange(count)[:, None] / count
        powers = np.arange(6)
        basis = [1, 5, 10, 10, 5, 1] * u**powers * (1-u)**(5-powers)
        times.append(knots[i] + duration * u[:, 0])
        positions.append(np.einsum("ij,jk->ik", basis, controls[i]))
    times.append(knots[-1:])
    positions.append(points[-1:])
    return np.concatenate(times), np.vstack(positions), waypoint_times
