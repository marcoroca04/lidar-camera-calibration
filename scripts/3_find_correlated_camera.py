from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import detect_chessboard_corners
from lidar_camera_calibration.constants import CHESSBOARD_SIZE, SCALE_FACTOR_CAMERA
from lidar_camera_calibration.data import file_name_to_ts, read_h5_lidar_file


def find_camera_candidates(
    lidar_file_name: str,
    lidar_timestamps: np.ndarray,
    camera_file_names: list[str],
) -> list[str]:
    """Return camera files captured during a LiDAR scan, ordered from the temporal midpoint outward."""
    lidar_start_us = file_name_to_ts(lidar_file_name)
    lidar_duration_us = (int(lidar_timestamps[-1]) - int(lidar_timestamps[0])) / 1_000
    lidar_end_us = lidar_start_us + lidar_duration_us
    lidar_mid_us = (lidar_start_us + lidar_end_us) / 2.0

    camera_candidates = [
        file_name
        for file_name in camera_file_names
        if lidar_start_us <= file_name_to_ts(file_name) <= lidar_end_us
    ]

    # Order candidates from the middle of theLiDAR scan outward, so we pick a frame
    # captured when the chessboard is held steady rather than being moved at the start/end.
    return sorted(
        camera_candidates,
        key=lambda fn: abs(file_name_to_ts(fn) - lidar_mid_us),
    )


def main() -> None:
    print(
        "Finding camera images corresponding to LiDAR images in which a chessboard was detected..."
    )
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

    detected_camera_names: list[str] = []
    matched_lidar_names: list[str] = []
    detected_camera_corners: list[np.ndarray] = []
    camera_image_size: tuple[int, int] | None = None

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
            image_file = camera_directory / candidate
            img = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            found, corners = detect_chessboard_corners(img, scale=SCALE_FACTOR_CAMERA)
            if found and corners is not None:
                print(
                    f"Found matching camera image with a detected chessboard for {lidar_img.name}"
                )

                current_size = (img.shape[1], img.shape[0])
                if camera_image_size is None:
                    camera_image_size = current_size
                elif current_size != camera_image_size:
                    raise ValueError(
                        f"Unexpected camera image size in {image_file}: {current_size}"
                    )

                detected_camera_names.append(image_file.name)
                matched_lidar_names.append(lidar_img.name)
                detected_camera_corners.append(corners.astype(np.float32))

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

    if not detected_camera_corners:
        raise RuntimeError("No matched camera chessboards detected")

    results_path = output_camera_directory / "detections.npz"
    np.savez_compressed(
        results_path,
        file_names=np.array(detected_camera_names),
        lidar_file_names=np.array(matched_lidar_names),
        corners=np.stack(detected_camera_corners),
        image_size=np.array(camera_image_size),
    )

    print(f"Matched camera chessboards: {len(detected_camera_names)}")
    print(f"Detection data: {results_path}")

    print("Correlation completed!")


if __name__ == "__main__":
    main()
