from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from lidar_camera_calibration.data import read_h5_lidar_file

DEPTH_MIN_MM = 0.0
DEPTH_MAX_MM = 6000.0


def project_lidar_to_camera_depth(
    points: np.ndarray,
    R_raw_to_cam: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """
    Project raw LiDAR 3D points into the camera frame and build a (H, W) depth map in mm.
    When multiple LiDAR points fall on the same pixel, keep the closest point (minimum Z > 0).
    """
    H, W = image_shape
    xyz_raw = points[:, :3].astype(np.float64)
    xyz_cam = xyz_raw @ R_raw_to_cam.T + T.reshape(1, 3)

    in_front = xyz_cam[:, 2] > 0.0
    xyz_cam = xyz_cam[in_front]
    if len(xyz_cam) == 0:
        return np.zeros((H, W), dtype=np.float64)

    uv, _ = cv2.projectPoints(
        xyz_cam,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        K,
        D,
    )
    uv = uv.reshape(-1, 2)

    u_f = uv[:, 0] + 0.5
    v_f = uv[:, 1] + 0.5
    in_bounds = (u_f >= 0.0) & (u_f < W) & (v_f >= 0.0) & (v_f < H)

    u = u_f[in_bounds].astype(np.int32)
    v = v_f[in_bounds].astype(np.int32)
    z = xyz_cam[in_bounds, 2]

    depth = np.full((H, W), np.inf, dtype=np.float64)
    np.minimum.at(depth, (v, u), z)
    depth[np.isinf(depth)] = 0.0
    return depth


def depth_to_point_cloud(depth, gray, K, D):
    """
    Back-project every pixel with a valid depth (> 0) in the camera frame (x right, y down, z forward).

    Args:
        depth: (H, W) depth in mm (z in the camera frame), 0 = no measurement.
        gray: (H, W) uint8 image with the same size, it gives the colour of the points.
        K, D: intrinsics of that image.

    Returns:
        points: (N, 3) x, y, z in mm.
        gray_values: (N,) uint8 grey value of each point.
    """
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    # normalised image coordinates (x/z, y/z), lens distortion removed
    xy = cv2.undistortPoints(
        np.stack([u, v], axis=1).astype(np.float64).reshape(-1, 1, 2), K, D
    ).reshape(-1, 2)
    return np.column_stack([xy[:, 0] * z, xy[:, 1] * z, z]), gray[v, u]


def subsample(points, gray_values, max_points, max_depth_mm):
    keep = points[:, 2] < max_depth_mm
    points, gray_values = points[keep], gray_values[keep]
    if len(points) > max_points:
        idx = np.random.default_rng(0).choice(len(points), max_points, replace=False)
        points, gray_values = points[idx], gray_values[idx]
    return points, gray_values


def plot_top_and_side_views(
    points,
    gray_values,
    max_points=300_000,
    max_depth_mm=8000,
    output_path: Path | None = None,
):
    """Static views (they work everywhere): from above (x-z) and from the side (z-y). Also a good check of the depth quality."""
    points, gray_values = subsample(points, gray_values, max_points, max_depth_mm)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].scatter(
        points[:, 0] / 1000,
        points[:, 2] / 1000,
        c=gray_values,
        cmap="gray",
        vmin=0,
        vmax=255,
        s=0.3,
        linewidths=0,
    )
    axes[0].set_xlabel("x, right (m)")
    axes[0].set_ylabel("z, forward (m)")
    axes[0].set_title("From above")
    axes[1].scatter(
        points[:, 2] / 1000,
        -points[:, 1] / 1000,
        c=gray_values,
        cmap="gray",
        vmin=0,
        vmax=255,
        s=0.3,
        linewidths=0,
    )
    axes[1].set_xlabel("z, forward (m)")
    axes[1].set_ylabel("up (m)")
    axes[1].set_title("From the side")
    for ax in axes:
        ax.set_facecolor("#202020")
        ax.set_aspect("equal")
    plt.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def show_point_cloud_3d(
    points,
    gray_values,
    max_points=150_000,
    point_size=1.5,
    max_depth_mm=8000,
    title="Camera pixels in 3D",
    output_path: Path | None = None,
):
    """Interactive 3D view (drag to rotate, wheel to zoom). Axes in metres: x right, y forward (depth), z up."""
    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError:
        return

    points, gray_values = subsample(
        points, gray_values, max_points, max_depth_mm
    )  # the browser has to draw them all
    fig = go.Figure(
        go.Scatter3d(
            x=(points[:, 0] / 1000).astype(np.float32),
            y=(points[:, 2] / 1000).astype(np.float32),
            z=(-points[:, 1] / 1000).astype(np.float32),
            mode="markers",
            marker={
                "size": point_size,
                "color": gray_values,
                "colorscale": "gray",
                "cmin": 0,
                "cmax": 255,
            },
        )
    )
    fig.update_layout(
        title=f"{title} ({len(points)} points)",
        scene={
            "xaxis_title": "x, right (m)",
            "yaxis_title": "z, forward (m)",
            "zaxis_title": "up (m)",
            "aspectmode": "data",
            "camera": {
                "eye": {"x": 0.0, "y": -1.5, "z": 0.5},
                "up": {"x": 0, "y": 0, "z": 1},
            },  # behind the camera, looking forward
        },
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        height=700,
    )
    if output_path is not None:
        fig.write_html(str(output_path))
    else:
        fig.show()


def plot_depth_overlay_on_camera(
    gray: np.ndarray,
    depth: np.ndarray,
    max_depth_mm: float = 8000.0,
    output_path: Path | None = None,
) -> None:
    """Plot the coloured LiDAR depth overlaid on the full-resolution grayscale camera image."""
    valid = (depth > DEPTH_MIN_MM) & (depth < max_depth_mm)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
    masked_depth = np.ma.masked_where(~valid, depth / 1000.0)
    im = ax.imshow(
        masked_depth,
        cmap="turbo_r",
        alpha=0.8,
        vmin=DEPTH_MIN_MM / 1000.0,
        vmax=max_depth_mm / 1000.0,
    )
    plt.colorbar(im, ax=ax, label="depth (m)", fraction=0.036, pad=0.04)
    ax.set_title("LiDAR depth overlaid on camera image")
    ax.axis("off")
    plt.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    extrinsics_path = Path("outputs/calibration/lidar_to_camera_extrinsics.npz")
    lidar_raw_directory = Path("Data/lidar_raw")
    camera_directory = Path("Data/rgb")

    overlay_directory = Path("outputs/results/depth_overlay")
    views_directory = Path("outputs/results/top_and_side_views")
    html_directory = Path("outputs/results/point_cloud_3d")
    overlay_directory.mkdir(parents=True, exist_ok=True)
    views_directory.mkdir(parents=True, exist_ok=True)
    html_directory.mkdir(parents=True, exist_ok=True)

    if not extrinsics_path.exists():
        raise FileNotFoundError(
            f"Extrinsics file not found at {extrinsics_path}. "
            "Run scripts/5_stereocalibration.py first."
        )

    with np.load(extrinsics_path) as cal:
        R_raw_to_cam = cal["R_raw_to_cam"]
        T = cal["T"]
        K = cal["camera_matrix"]
        D = cal["dist_coefs"]
        lidar_file_names = cal["lidar_file_names"]
        camera_file_names = cal["camera_file_names"]

    print(
        f"Generating projections and 3D views for {len(lidar_file_names)} inlier pairs..."
    )

    for idx, (lidar_name, camera_name) in enumerate(
        zip(lidar_file_names, camera_file_names), start=1
    ):
        stem = Path(str(lidar_name)).stem
        lidar_h5_path = lidar_raw_directory / f"{stem}.h5"
        camera_img_path = camera_directory / str(camera_name)

        print(
            f"[{idx}/{len(lidar_file_names)}] {lidar_h5_path.name} <-> {camera_img_path.name}"
        )

        lidar_points, _ = read_h5_lidar_file(str(lidar_h5_path))
        if lidar_points is None:
            continue

        gray = cv2.imread(str(camera_img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue

        depth = project_lidar_to_camera_depth(
            lidar_points,
            R_raw_to_cam,
            T,
            K,
            D,
            gray.shape,
        )
        overlay_path = overlay_directory / f"{stem}.png"
        views_path = views_directory / f"{stem}.png"
        html_path = html_directory / f"{stem}.html"

        plot_depth_overlay_on_camera(
            gray,
            depth,
            max_depth_mm=DEPTH_MAX_MM,
            output_path=overlay_path,
        )

        points_3d, gray_values_3d = depth_to_point_cloud(depth, gray, K, D)
        print(
            f"  {len(points_3d)} points, depth from "
            f"{points_3d[:, 2].min() / 1000:.2f} m to {points_3d[:, 2].max() / 1000:.2f} m"
        )
        plot_top_and_side_views(points_3d, gray_values_3d, output_path=views_path)
        show_point_cloud_3d(points_3d, gray_values_3d, output_path=html_path)

    print("Saved all results to outputs/results/")


if __name__ == "__main__":
    main()
