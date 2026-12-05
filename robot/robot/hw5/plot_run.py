import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from localization import rotation_matrix


def coverage_history(rows, settings):
    xmin, ymin, xmax, ymax = settings["BOUNDS"]
    columns = math.ceil((xmax - xmin) / settings["GRID_SIZE"])
    rows_count = math.ceil((ymax - ymin) / settings["GRID_SIZE"])
    grid_x = xmin + (np.arange(columns) + 0.5) * (xmax - xmin) / columns
    grid_y = ymin + (np.arange(rows_count) + 0.5) * (ymax - ymin) / rows_count
    xx, yy = np.meshgrid(grid_x, grid_y)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    inset = settings["WALL_INSET"]
    core = (
        (points[:, 0] >= xmin + inset)
        & (points[:, 0] <= xmax - inset)
        & (points[:, 1] >= ymin + inset)
        & (points[:, 1] <= ymax - inset)
    )
    visited = np.zeros(len(points), dtype=bool)
    history = []
    previous = None
    for row in rows:
        end = np.array([float(row[key]) for key in ("x", "y")])
        start = previous if previous is not None and row["phase"] == "motion" else end
        delta = end - start
        squared_length = float(delta @ delta)
        fraction = (
            np.clip((points - start) @ delta / squared_length, 0.0, 1.0)
            if squared_length
            else np.zeros(len(points))
        )
        nearest = start + fraction[:, None] * delta
        visited |= np.sum((points - nearest) ** 2, axis=1) <= settings["COVERAGE_RADIUS"] ** 2
        history.append((100 * visited.mean(), 100 * visited[core].mean()))
        previous = end
    return grid_x, grid_y, visited.reshape(rows_count, columns), np.asarray(history)


def control_flow(plt, destination):
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    boxes = {
        "observe": (3.4, 8.7, "Stop, settle, read AprilTags"),
        "ekf": (3.4, 7.3, "EKF pose + uncertainty"),
        "safe": (3.4, 5.9, "Boundary / time / process checks"),
        "ready": (3.4, 4.5, "Fresh tags + confident pose?"),
        "target": (3.4, 3.1, "Next sweep waypoint"),
        "pulse": (3.4, 1.7, "Guard motion; turn or drive pulse"),
        "scan": (8.0, 4.5, "Safe scan\n(max. one rotation)"),
        "stop": (8.0, 6.6, "STOP + save logs\nunsafe / lost / failed"),
        "done": (8.0, 3.1, "STOP + save logs\nroute complete"),
    }
    for key, (x, y, label) in boxes.items():
        color = "#e7edf5" if key not in ("stop", "done") else "#f5e7df"
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.65, y - 0.43),
                3.3,
                0.86,
                boxstyle="round,pad=0.06",
                fc=color,
                ec="#44556b",
            )
        )
        ax.text(x, y, label, ha="center", va="center", fontsize=10)

    def arrow(start, end, label="", offset=(0.0, 0.0)):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "->", "color": "#44556b"})
        ax.text(
            (start[0] + end[0]) / 2 + offset[0],
            (start[1] + end[1]) / 2 + offset[1],
            label,
            ha="center",
            va="center",
            fontsize=9,
        )

    for a, b in (
        ("observe", "ekf"),
        ("ekf", "safe"),
        ("safe", "ready"),
        ("ready", "target"),
        ("target", "pulse"),
    ):
        x, y, _ = boxes[a]
        xx, yy, _ = boxes[b]
        arrow((x, y - 0.49), (xx, yy + 0.49), "yes" if a == "ready" else "", (0.35, 0))
    arrow((5.11, 5.9), (6.29, 6.6), "fail", (0.0, 0.25))
    arrow((5.11, 4.5), (6.29, 4.5), "no", (0.0, 0.2))
    arrow((8.0, 4.99), (8.0, 6.11), "fail", (0.3, 0.0))
    arrow((5.11, 3.1), (6.29, 3.1), "done", (0.0, 0.2))

    ax.plot([3.4, 3.4, 0.5, 0.5], [1.21, 0.75, 0.75, 8.7], color="#44556b", lw=1)
    arrow((0.5, 8.7), (1.69, 8.7))
    ax.text(0.35, 4.3, "predict motion + log", rotation=90, ha="center", fontsize=9)
    ax.plot([9.71, 9.9, 9.9, 3.4], [4.5, 4.5, 9.6, 9.6], color="#44556b", lw=1)
    arrow((3.4, 9.6), (3.4, 9.19))
    ax.set_title(
        "HW5 control flow: safety and localization override coverage",
        fontsize=14,
        pad=12,
    )
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def tag_sightings_plot(plt, folder, rows, observations, settings):
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    poses = np.array([[float(row[key]) for key in ("x", "y", "yaw")] for row in rows])
    projected = []
    for reading in observations:
        prior = np.array([float(reading[key]) for key in ("prior_x", "prior_y", "prior_yaw")])
        camera = prior[:2] + rotation_matrix(prior[2]) @ np.array(settings["CAMERA_OFFSET"])
        measurement = np.array([float(reading["forward"]), float(reading["left"])])
        world = camera + rotation_matrix(prior[2] + settings["CAMERA_YAW"]) @ measurement
        projected.append((reading, prior[:2], world))

    fig, ax = plt.subplots(figsize=(10, 10))
    xmin, ymin, xmax, ymax = settings["BOUNDS"]
    ax.add_patch(
        Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            facecolor="#f8fafc",
            edgecolor="#334155",
            zorder=0,
        )
    )
    ax.plot(
        poses[:, 0],
        poses[:, 1],
        color="#2563eb",
        alpha=0.7,
        linewidth=1.3,
        label="Estimated robot path",
    )
    for accepted, color, label in (
        (1, "#16a34a", "Accepted sightings"),
        (0, "#dc2626", "Rejected sightings"),
    ):
        selected = [
            (reading, origin, point)
            for reading, origin, point in projected
            if int(reading["accepted"]) == accepted
        ]
        if not selected:
            continue
        ax.add_collection(
            LineCollection(
                [[origin, point] for _, origin, point in selected],
                colors=color,
                linewidths=0.5,
                alpha=0.2,
            )
        )
        points = np.array([point for _, _, point in selected])
        ax.scatter(points[:, 0], points[:, 1], c=color, s=20, alpha=0.65, label=label)
        for reading, _, point in selected:
            ax.annotate(
                reading["tag"].split(":")[-1],
                point,
                xytext=(3, -7),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )
    landmarks = np.array(list(settings["LANDMARKS"].values()))
    ax.scatter(
        landmarks[:, 0],
        landmarks[:, 1],
        marker="s",
        s=90,
        facecolors="none",
        edgecolors="#0f172a",
        linewidths=2,
        label="Mapped tag positions",
        zorder=4,
    )
    for key, xy in settings["LANDMARKS"].items():
        ax.annotate(
            key.split(":")[-1],
            xy,
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
        )
    ax.set(
        title="HW5 survey — where the robot saw each tag",
        xlabel="x (m)",
        ylabel="y (m)",
        aspect="equal",
    )
    ax.margins(0.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.text(
        0.10,
        0.025,
        "Faint lines join the estimated axle position to each sighting.\n"
        "Sightings use the pose before fusion and include pose-estimation error.",
        fontsize=10,
    )
    fig.subplots_adjust(bottom=0.19, top=0.93)
    fig.savefig(folder / "plots" / "tag_sightings.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_run(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.colors import ListedColormap

    run_settings = json.loads((folder / "settings.json").read_text())
    settings = run_settings["config"]
    result = json.loads((folder / "result.json").read_text())
    with (folder / "trajectory.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(
            "This run stopped before recording any poses; inspect result.json and hardware logs."
        )
    with (folder / "observations.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    plots = folder / "plots"
    plots.mkdir(exist_ok=True)
    times = np.array([float(row["time"]) for row in rows])
    pose = np.array([[float(row[key]) for key in ("x", "y", "yaw")] for row in rows])
    label = "ROBOT RUN - estimated coverage"
    _, _, covered, history = coverage_history(rows, settings)
    xmin, ymin, xmax, ymax = settings["BOUNDS"]
    inset = settings["WALL_INSET"]
    width, height = xmax - xmin - 2 * inset, ymax - ymin - 2 * inset
    lanes = math.ceil(height / settings["LANE_SPACING"]) + 1
    start = settings["START"][:2]
    route = np.array([start, *run_settings["route"]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.1), layout="constrained")
    for ax in axes:
        ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, lw=1.5))
        ax.add_patch(
            Rectangle(
                (xmin + inset, ymin + inset),
                width,
                height,
                fill=False,
                ls=":",
                ec="#d97706",
                label="Sweep interior",
            )
        )
        ax.set(
            xlim=(xmin - 0.13, xmax + 0.13),
            ylim=(ymin - 0.13, ymax + 0.13),
            xlabel="x (m)",
            ylabel="y (m)",
            aspect="equal",
        )
    axes[0].plot(*route.T, "--", color="#9ca3af", lw=1, label="Planned route")

    segments = []
    for i in range(1, len(rows)):
        if rows[i]["phase"] == "motion":
            segments.extend([pose[i - 1, :2], pose[i, :2], [np.nan, np.nan]])
    if segments:
        axes[0].plot(*np.asarray(segments).T, color="#2563eb", lw=1, label="EKF motion segments")
    for family in settings["TAG_SIZES"]:
        xy = np.array(
            [
                point
                for key, point in settings["LANDMARKS"].items()
                if key.startswith("tag" + family + ":")
            ]
        )
        if len(xy):
            axes[0].scatter(*xy.T, marker="s", s=20, label=family)
    axes[0].scatter(*pose[0, :2], marker="o", color="black", s=25, label="Start")
    axes[0].scatter(*pose[-1, :2], marker="x", color="black", s=35, label="End")
    axes[0].set_title("Plan and trajectory")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    axes[1].imshow(
        covered,
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        cmap=ListedColormap(["#f0f1f3", "#93c5fd"]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
        zorder=-1,
    )
    axes[1].set_title("Estimated covered cells")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{label} | {result['status']}", fontsize=12)
    fig.savefig(plots / "trajectory.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(times, history[:, 0], color="#2563eb", label="Full arena - estimate")
    ax.plot(times, history[:, 1], color="#d97706", label="Sweep interior - estimate")
    ax.set(
        xlabel="Time since run start (s)",
        ylabel="Covered cell centres (%)",
        ylim=(0, 102),
        title=f"{label} | coverage over time",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig(plots / "coverage.png", dpi=180)
    plt.close(fig)

    position_uncertainty = np.array([float(row["position_std"]) for row in rows])
    heading_uncertainty = np.array([float(row["heading_std"]) for row in rows])
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, layout="constrained")
    axes[0].plot(times, position_uncertainty, label="Largest position standard deviation")
    axes[0].axhline(
        settings["MAX_POSITION_STD"],
        color="#dc2626",
        ls="--",
        label="Translation threshold",
    )
    axes[1].plot(times, np.degrees(heading_uncertainty), label="Heading standard deviation")
    axes[1].axhline(
        np.degrees(settings["MAX_HEADING_STD"]),
        color="#dc2626",
        ls="--",
        label="Translation threshold",
    )
    axes[0].set(
        ylabel="Position uncertainty (m)",
        title=f"{label} | EKF uncertainty (not measured error)",
    )
    axes[1].set(ylabel="Heading uncertainty (deg)", xlabel="Time since run start (s)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(plots / "localization.png", dpi=180)
    plt.close(fig)
    control_flow(plt, plots / "control_flow.png")
    tag_sightings_plot(plt, folder, rows, observations, settings)

    def clearance(xy):
        return (
            float(
                np.min(
                    np.column_stack(
                        (
                            xy[:, 0] - xmin,
                            xmax - xy[:, 0],
                            xy[:, 1] - ymin,
                            ymax - xy[:, 1],
                        )
                    )
                )
            )
            - settings["ROBOT_RADIUS"]
        )

    metrics = {
        "status": result["status"],
        "elapsed_seconds": float(times[-1]),
        "model_distance_m": sum(float(row["distance"]) for row in rows),
        "estimated_full_arena_coverage_percent": float(history[-1, 0]),
        "estimated_interior_coverage_percent": float(history[-1, 1]),
        "estimated_min_body_wall_clearance_m": clearance(pose[:, :2]),
        "arena_area_m2": (xmax - xmin) * (ymax - ymin),
        "interior_area_m2": width * height,
        "coverage_radius_m": settings["COVERAGE_RADIUS"],
        "grid_max_cell_size_m": settings["GRID_SIZE"],
        "lane_count": lanes,
        "actual_lane_spacing_m": height / (lanes - 1),
        "accepted_tag_updates": sum(int(row["accepted"]) for row in observations),
        "rejected_tag_updates": sum(1 - int(row["accepted"]) for row in observations),
        "relocalization_pulses": sum(
            row["phase"] == "motion" and row["behavior"] == "relocalize" for row in rows
        ),
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())
    with (folder / "coverage.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "estimated_full_percent", "estimated_interior_percent"])
        for i, row in enumerate(history):
            writer.writerow([times[i], *row])
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate figures and metrics from a recorded robot run."
    )
    parser.add_argument("run_folder", type=Path)
    folder = parser.parse_args().run_folder
    metrics = plot_run(folder)
    print(json.dumps(metrics, indent=2))
    print(f"Figures: {(folder / 'plots').resolve()}")
