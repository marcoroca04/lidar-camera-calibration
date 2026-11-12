import cv2
from pathlib import Path

from lidar_camera_calibration.data import read_h5_lidar_file
from lidar_camera_calibration.calibration import *
from lidar_camera_calibration.lidar_projection import lidar_point_to_image

def main():
    print("Generating LiDAR images from raw data...")
    lidar_directory = Path("Data/lidar_raw")
    output_directory = Path("outputs/lidar_images")
    output_directory.mkdir(parents=True, exist_ok=True)

    lidar_files = sorted(lidar_directory.glob("*.h5"))
    if not lidar_files:
        raise FileNotFoundError(f"No LiDAR files found in {lidar_directory}")

    for file in lidar_files:
        points, _ = read_h5_lidar_file(str(file))
        if points is None:
            continue

        image = lidar_point_to_image(
            points,
            VIRTUAL_LIDAR_IMAGE_HEIGHT,
            VIRTUAL_LIDAR_IMAGE_WIDTH,
            VIRTUAL_LIDAR_FOCAL_X,
            VIRTUAL_LIDAR_FOCAL_Y,
        )
        output_path = output_directory / f"{file.stem}.png"
        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"Unable to save image to {output_path}")

    print("Generation completed!")


if __name__ == "__main__":
    main()

