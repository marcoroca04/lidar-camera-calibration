from pathlib import Path

import cv2
import numpy as np

import lidar_camera_calibration.constants
import lidar_camera_calibration.data
import lidar_camera_calibration.lidar_projection


def colorize_image(image: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Map scalar values to BGR colors while keeping missing measurements black."""
    color_image = cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    color_image[~valid_mask] = 0
    return color_image


def colorize_depth(depth_image: np.ndarray) -> np.ndarray:
    """Normalize valid depth values before applying a color map."""
    valid_mask = depth_image > 0
    color_input = np.zeros(depth_image.shape, dtype=np.uint8)
    if np.any(valid_mask):
        valid_depth = depth_image[valid_mask].astype(np.float32)
        depth_min = valid_depth.min()
        depth_range = valid_depth.max() - depth_min
        if depth_range > 0:
            color_input[valid_mask] = np.clip(
                (valid_depth - depth_min) * 255 / depth_range,
                0,
                255,
            ).astype(np.uint8)
    return colorize_image(color_input, valid_mask)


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

        reflectivity_image, depth_image = lidar_camera_calibration.lidar_projection.lidar_point_to_image(
            points,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_IMAGE_HEIGHT,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_IMAGE_WIDTH,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_FOCAL_X,
            lidar_camera_calibration.constants.VIRTUAL_LIDAR_FOCAL_Y,
        )

        # Save colorized images for visual inspection.
        reflectivity_color = colorize_image(
            reflectivity_image,
            reflectivity_image > 0,
        )
        depth_color = colorize_depth(depth_image)

        reflectivity_path = reflectivity_directory / f"{file.stem}.png"
        depth_path = depth_directory / f"{file.stem}.png"
        if not cv2.imwrite(str(reflectivity_path), reflectivity_color):
            raise RuntimeError(f"Unable to save image to {reflectivity_path}")
        if not cv2.imwrite(str(depth_path), depth_color):
            raise RuntimeError(f"Unable to save image to {depth_path}")

    print("Generation completed!")

if __name__ == "__main__":
    main()