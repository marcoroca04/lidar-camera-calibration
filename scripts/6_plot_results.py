from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.constants import DEPTH_MAX_MM
from lidar_camera_calibration.data import read_h5_lidar_file
from lidar_camera_calibration.visualization import (
    depth_to_point_cloud,
    plot_depth_overlay_on_camera,
    plot_top_and_side_views,
    project_lidar_to_camera_depth,
    show_point_cloud_3d,
)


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
