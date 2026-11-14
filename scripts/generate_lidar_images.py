from pathlib import Path

import cv2
import numpy as np

import lidar_camera_calibration.constants
import lidar_camera_calibration.data
import lidar_camera_calibration.lidar_projection
import lidar_camera_calibration.chessboard

def main():
    print("Generating LiDAR images from raw data...")
    lidar_directory = Path("Data/lidar_raw")
    reflectivity_directory = Path("outputs/lidar_images/reflectivity")
    depth_directory = Path("outputs/lidar_images/depth")
    reflectivity_directory.mkdir(parents=True, exist_ok=True)
    depth_directory.mkdir(parents=True, exist_ok=True)

    lidar_files = sorted(lidar_directory.glob("*.h5"))
    if not lidar_files:
        raise FileNotFoundError(f"No LiDAR files found in {lidar_directory}")

    for file in lidar_files:
        points, _ = lidar_camera_calibration.data.read_h5_lidar_file(str(file))
        if points is None:
            continue

        reflectivity_image, _ = lidar_camera_calibration.lidar_projection.lidar_point_to_image(
            points,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_IMAGE_HEIGHT,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_IMAGE_WIDTH,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_FOCAL_X,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_FOCAL_Y,
        )

        #reflectivity_image = lidar_camera_calibration.chessboard.exp_op(reflectivity_image, 0.45) # correct with proper r
        #reflectivity_image = lidar_camera_calibration.chessboard.selective_impulse_median(reflectivity_image,3)
        reflectivity_path = reflectivity_directory / f"{file.stem}.png"
    
        if not cv2.imwrite(str(reflectivity_path), reflectivity_image):
            raise RuntimeError(f"Unable to save image to {reflectivity_path}")

    print("Generation completed!")

if __name__ == "__main__":
    main()
