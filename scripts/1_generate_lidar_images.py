from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.constants import *
from lidar_camera_calibration.data import read_h5_lidar_file
from lidar_camera_calibration.lidar_projection import lidar_point_to_image


def main():
    print("Generating LiDAR images from raw data...")
    lidar_directory = Path("Data/lidar_raw")
    reflectivity_directory = Path("outputs/lidar_images/")
    reflectivity_directory.mkdir(parents=True, exist_ok=True)

    lidar_files = sorted(lidar_directory.glob("*.h5"))
    if not lidar_files:
        raise FileNotFoundError(f"No LiDAR files found in {lidar_directory}")

    for file in lidar_files:
        points, _ = read_h5_lidar_file(str(file))
        if points is None:
            continue

        raw_points = np.asarray(points, dtype=np.int32, order="C")
        virtual_points = raw_points.copy(order="C")
        virtual_points[:, :3] = (
            raw_points[:, :3] @ RAW_LIDAR_TO_VIRTUAL_LIDAR.T
        )
        reflectivity_image = lidar_point_to_image(
            virtual_points,
            VIRTUAL_LIDAR_IMAGE_HEIGHT,
            VIRTUAL_LIDAR_IMAGE_WIDTH,
            VIRTUAL_LIDAR_FOCAL_X,
            VIRTUAL_LIDAR_FOCAL_Y,
        )

        reflectivity_path = reflectivity_directory / f"{file.stem}.png"

        if not cv2.imwrite(str(reflectivity_path), reflectivity_image):
            raise RuntimeError(f"Unable to save image to {reflectivity_path}")

    print("Generation completed!")


if __name__ == "__main__":
    main()
