from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import (
    CHESSBOARD_SIZE,
    detect_chessboard_corners,
)


def main() -> None:
    print("Starting chessboard detection for lidar images...")
    image_directory = Path("outputs/lidar_images")
    output_directory = Path("outputs/lidar_chessboards")

    image_files = sorted(image_directory.glob("*.png"))
    if not image_files:
        raise FileNotFoundError(f"No LiDAR images found in {image_directory}")

    output_directory.mkdir(parents=True, exist_ok=True)
    detected_files: list[Path] = []
    detected_corners: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for image_file in image_files:
        image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        current_size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise ValueError(f"Unexpected image size in {image_file}: {current_size}")

        found, corners = detect_chessboard_corners(image)
        if not found or corners is None:
            print(f"No chessboard was detected in {image_file.name}!")
            continue

        print(f"Chessboard detected in {image_file.name}!")  
        visualization = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.drawChessboardCorners(
            visualization,
            CHESSBOARD_SIZE,
            corners,
            found,
        )
        output_path = output_directory / image_file.name
        if not cv2.imwrite(str(output_path), visualization):
            raise RuntimeError(f"Unable to save image to {output_path}")

        detected_files.append(image_file)
        detected_corners.append(corners)

    if image_size is None:
        raise RuntimeError("No readable LiDAR images found")
    if not detected_corners:
        raise RuntimeError("No LiDAR chessboards detected")

    results_path = output_directory / "detections.npz"
    np.savez_compressed(
        results_path,
        file_names=np.array([path.name for path in detected_files]),
        corners=np.stack(detected_corners).astype(np.float32),
        image_size=np.array(image_size),
    )
    print("******************************")
    print(f"Detected chessboards: {len(detected_files)}")
    for image_file in detected_files:
        print(f"  {image_file.name}")
    print(f"Detection data: {results_path}")
    print(f"Output directory: {output_directory}")


if __name__ == "__main__":
    main()
