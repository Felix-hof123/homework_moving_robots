from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_generator import generate_trajectory


def main():
    # Reuse the same cylinders on every run for reproducible results.
    np.random.seed(42)
    env = FlightEnvironment(50)
    start = (1, 2, 0)
    goal = (18, 18, 3)

    begin = perf_counter()
    path = plan_path(env, start, goal)
    path_time = perf_counter() - begin

    begin = perf_counter()
    times, trajectory, waypoint_times = generate_trajectory(path, env=env)
    trajectory_time = perf_counter() - begin

    path_length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    print(f"Path: {path_length:.3f} m, {len(path)} waypoints, {path_time * 1000:.2f} ms")
    print(f"Trajectory: {times[-1]:.3f} s, {trajectory_time * 1000:.2f} ms to generate")

    env.plot_cylinders(path, show=False)
    scene = plt.gca()
    scene.lines[0].set(linestyle="--", label="A* path")
    scene.plot(*trajectory.T, color="tab:red", linewidth=2, label="Minimum jerk")
    scene.scatter(*path.T, color="tab:orange", s=25, label="Waypoints")
    scene.legend()

    figure, axes = plt.subplots(3, 1, sharex=True, layout="constrained")
    for axis, coordinate, label in zip(axes, range(3), ("x", "y", "z")):
        axis.plot(times, trajectory[:, coordinate], label="Trajectory")
        axis.scatter(
            waypoint_times, path[:, coordinate], color="tab:orange",
            zorder=3, label="Waypoints",
        )
        axis.set_ylabel(f"{label} (m)")
        axis.grid(alpha=0.3)
    axes[0].legend()
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("Minimum-jerk trajectory")
    plt.show()


if __name__ == "__main__":
    main()
