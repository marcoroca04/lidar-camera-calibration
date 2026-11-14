from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import detect_chessboard_corners
from lidar_camera_calibration.constants import CHESSBOARD_SIZE
from lidar_camera_calibration.data import file_name_to_ts, read_h5_lidar_file


def find_camera_candidates(
    lidar_file_name: str,
    lidar_timestamps: np.ndarray,
    camera_file_names: list[str],
) -> list[str]:
    """Return camera files captured during a LiDAR scan."""
    lidar_start_us = file_name_to_ts(lidar_file_name)
    lidar_duration_us = (int(lidar_timestamps[-1]) - int(lidar_timestamps[0])) / 1_000
    lidar_end_us = lidar_start_us + lidar_duration_us

    camera_candidates = [
        file_name
        for file_name in camera_file_names
        if lidar_start_us <= file_name_to_ts(file_name) <= lidar_end_us
    ]

    return sorted(camera_candidates, key=file_name_to_ts)


def main() -> None:
    lidar_images_directory = Path("outputs/lidar_chessboards")
    lidar_raw_data_directory = Path("Data/lidar_raw")
    camera_directory = Path("Data/rgb")
    output_camera_directory = Path("outputs/camera_chessboards")

    if not output_camera_directory.exists():
        output_camera_directory.mkdir(parents=True, exist_ok=True)

    lidar_images = sorted(lidar_images_directory.glob("*.png"))
    camera_files = sorted(camera_directory.glob("*.png"))

    if not lidar_images:
        raise FileNotFoundError(f"No LiDAR images found in {lidar_images_directory}")
    if not camera_files:
        raise FileNotFoundError(f"No camera files found in {camera_directory}")

    for lidar_img in lidar_images:
        lidar_path = lidar_raw_data_directory / (lidar_img.stem + ".h5")
        _, lidar_timestamps = read_h5_lidar_file(str(lidar_path))

        if lidar_timestamps is None:
            raise RuntimeError(f"Unable to read timestamps from {lidar_img.stem}")

        candidates = find_camera_candidates(
            lidar_img.name,
            lidar_timestamps,
            [camera_file.name for camera_file in camera_files],
        )

        print(f"LiDAR: {lidar_img.name}")
        print(f"Camera candidates: {len(candidates)}")
        for candidate in candidates:
            print(f"  {candidate}")
            image_file = camera_directory / candidate
            img = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            found, corners = detect_chessboard_corners(img, scale=1.0)
            if found and corners is not None:
                visualization = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(
                    visualization,
                    CHESSBOARD_SIZE,
                    corners,
                    found,
                )
                output_path = output_camera_directory / lidar_img.name
                if not cv2.imwrite(str(output_path), visualization):
                    raise RuntimeError(f"Unable to save image to {output_path}")
                break

if __name__ == "__main__":
    main()
