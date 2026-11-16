from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import (
    build_chessboard_points,
    detect_chessboard_corners,
)
from lidar_camera_calibration.constants import SCALE_FACTOR_CAMERA

# Sample 1 every IMAGE_STRIDE files from Data/rgb to avoid processing all 762 images
IMAGE_STRIDE = 15


def main() -> None:
    print("Starting camera calibration...")
    camera_directory = Path("Data/rgb")
    output_directory = Path("outputs/camera_calibration")
    output_directory.mkdir(parents=True, exist_ok=True)

    sampled_files = sorted(camera_directory.glob("*.png"))[::IMAGE_STRIDE]
    if not sampled_files:
        raise FileNotFoundError(f"No camera images found in {camera_directory}")

    pattern_points = build_chessboard_points()
    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for image_file in sampled_files:
        img = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        current_size = (img.shape[1], img.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError(f"Unexpected image size in {image_file}: {current_size}")

        found, corners = detect_chessboard_corners(img, scale=SCALE_FACTOR_CAMERA)
        if not found or corners is None:
            print(f"No chessboard was detected in {image_file.name}!")
            continue

        print(f"Chessboard detected in {image_file.name}!")
        img_points.append(corners.reshape(-1, 2))
        obj_points.append(pattern_points)

    if image_size is None or not img_points:
        raise RuntimeError("No chessboards detected in the sampled camera images")

    rms, camera_matrix, dist_coefs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        image_size,
        None,
        None,
    )

    print(f"\nRMS: {rms}")
    print(f"camera matrix:\n{camera_matrix}")
    print(f"distortion coefficients: {dist_coefs.ravel()}")

    results_path = output_directory / "calibration.npz"
    np.savez_compressed(
        results_path,
        rms=np.array(rms),
        camera_matrix=camera_matrix,
        dist_coefs=dist_coefs,
        rvecs=np.stack(rvecs),
        tvecs=np.stack(tvecs),
        image_size=np.array(image_size),
    )
    print(f"Calibration saved to: {results_path}")


if __name__ == "__main__":
    main()
