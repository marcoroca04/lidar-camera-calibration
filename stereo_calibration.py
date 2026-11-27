import shutil
from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import (
    build_chessboard_points,
    detect_chessboard_corners,
)
from lidar_camera_calibration.constants import *
from lidar_camera_calibration.data import read_h5_lidar_file
from lidar_camera_calibration.lidar_projection import lidar_point_to_image
from lidar_camera_calibration.matching import find_camera_candidates
from lidar_camera_calibration.paths import find_project_root
from lidar_camera_calibration.visualization import (
    depth_to_point_cloud,
    plot_depth_overlay_on_camera,
    plot_top_and_side_views,
    project_lidar_to_camera_depth,
)


def main() -> None:
    # Set up paths and directories
    root = find_project_root()
    lidar_raw_directory = root / "Data/lidar_raw"
    camera_directory = root / "Data/rgb"
    lidar_images_directory = root / "outputs/lidar_images"
    lidar_chessboards_directory = root / "outputs/lidar_chessboards"
    camera_chessboards_directory = root / "outputs/camera_chessboards"
    results_directory = root / "outputs/results"

    for directory in (
        lidar_images_directory,
        lidar_chessboards_directory,
        camera_chessboards_directory,
        results_directory,
    ):
        # Remove existing directory and create a new one
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Generate LiDAR images from raw data
    print("1. Generating LiDAR images from raw data...")
    lidar_files = sorted(lidar_raw_directory.glob("*.h5"))
    if not lidar_files:
        raise FileNotFoundError(f"No LiDAR files found in {lidar_raw_directory}")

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
        output_path = lidar_images_directory / f"{file.stem}.png"
        if not cv2.imwrite(str(output_path), reflectivity_image):
            raise RuntimeError(f"Unable to save image to {output_path}")
    print("Generation completed!")

    # 2. Detect chessboard corners in LiDAR images
    print("2. Starting chessboard detection for LiDAR images...")
    lidar_image_files = sorted(lidar_images_directory.glob("*.png"))
    if not lidar_image_files:
        raise FileNotFoundError(f"No LiDAR images found in {lidar_images_directory}")

    lidar_names: list[str] = []
    lidar_corners: list[np.ndarray] = []
    lidar_image_size: tuple[int, int] | None = None
    for image_file in lidar_image_files:
        image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        current_size = (image.shape[1], image.shape[0])
        if lidar_image_size is None:
            lidar_image_size = current_size
        elif current_size != lidar_image_size:
            raise ValueError(f"Unexpected image size in {image_file}")

        found, corners = detect_chessboard_corners(image)
        if not found or corners is None:
            continue
        visualization = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.drawChessboardCorners(visualization, CHESSBOARD_SIZE, corners, found)
        output_path = lidar_chessboards_directory / image_file.name
        if not cv2.imwrite(str(output_path), visualization):
            raise RuntimeError(f"Unable to save image to {output_path}")
        lidar_names.append(image_file.name)
        lidar_corners.append(corners.reshape(-1, 2).astype(np.float32))

    if lidar_image_size is None or not lidar_corners:
        raise RuntimeError("No LiDAR chessboards detected")
    print(f"Detected chessboards: {len(lidar_corners)}")

    # 3. Find corresponding camera images for each LiDAR image
    print("3. Finding corresponding camera images...")
    camera_files = sorted(camera_directory.glob("*.png"))
    if not camera_files:
        raise FileNotFoundError(f"No camera files found in {camera_directory}")
    camera_names: list[str] = []
    matched_lidar_names: list[str] = []
    camera_corners: list[np.ndarray] = []
    camera_image_size: tuple[int, int] | None = None
    for lidar_name in lidar_names:
        lidar_path = lidar_raw_directory / f"{Path(lidar_name).stem}.h5"
        _, timestamps = read_h5_lidar_file(str(lidar_path))
        if timestamps is None:
            raise RuntimeError(f"Unable to read timestamps from {lidar_name}")
        candidates = find_camera_candidates(
            lidar_name,
            timestamps,
            [file.name for file in camera_files],
        )
        for candidate in candidates:
            image_file = camera_directory / candidate
            image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            found, corners = detect_chessboard_corners(
                image,
                scale=SCALE_FACTOR_CAMERA,
            )
            if not found or corners is None:
                continue
            current_size = (image.shape[1], image.shape[0])
            if camera_image_size is None:
                camera_image_size = current_size
            elif current_size != camera_image_size:
                raise ValueError(f"Unexpected camera image size in {image_file}")
            visualization = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.drawChessboardCorners(visualization, CHESSBOARD_SIZE, corners, found)
            output_path = camera_chessboards_directory / lidar_name
            if not cv2.imwrite(str(output_path), visualization):
                raise RuntimeError(f"Unable to save image to {output_path}")
            camera_names.append(candidate)
            matched_lidar_names.append(lidar_name)
            camera_corners.append(corners.reshape(-1, 2).astype(np.float32))
            break

    if camera_image_size is None or not camera_corners:
        raise RuntimeError("No matched camera chessboards detected")
    print(f"Matched camera chessboards: {len(camera_corners)}")

    # 4. Camera calibration
    print("4. Starting camera calibration...")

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
            # print(f"No chessboard was detected in {image_file.name}!")
            continue

        # print(f"Chessboard detected in {image_file.name}!")
        img_points.append(corners.reshape(-1, 2))
        obj_points.append(pattern_points)

    if image_size is None or not img_points:
        raise RuntimeError("No chessboards detected in the sampled camera images")

    rms, camera_matrix, dist_coefs, _, _ = cv2.calibrateCamera(
        obj_points,
        img_points,
        image_size,
        None,
        None,
    )

    print(f"\nRMS: {rms}")
    print(f"camera matrix:\n{camera_matrix}")
    print(f"distortion coefficients: {dist_coefs.ravel()}")

    # 5. Map each LiDAR filename to its 2D corners so pairs align with camera_corners
    print("5. Performing stereo calibration...")
    lidar_corners_by_name = dict(zip(lidar_names, lidar_corners))
    image_points_lidar = [lidar_corners_by_name[name] for name in matched_lidar_names]
    image_points_camera = camera_corners
    pattern_points = build_chessboard_points()
    object_points = [pattern_points for _ in image_points_lidar]
    image_size = (int(camera_image_size[0]), int(camera_image_size[1]))
    camera_matrix = camera_matrix.copy()
    camera_distortion = dist_coefs.copy()
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros((3, 1), dtype=np.float64)

    (
        rms,
        _camera_matrix_1,
        _distortion_1,
        _camera_matrix_2,
        _distortion_2,
        rotation,
        translation,
        _essential,
        _fundamental,
        _rvecs,
        _tvecs,
        per_view_errors,
    ) = cv2.stereoCalibrateExtended(
        object_points,
        image_points_lidar,
        image_points_camera,
        VIRTUAL_LIDAR_CAMERA_MATRIX.copy(),
        VIRTUAL_LIDAR_DIST_COEFS.copy(),
        camera_matrix.copy(),
        camera_distortion.copy(),
        image_size,
        rotation,
        translation,
        flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
    )

    inliers = [
        index
        for index, error in enumerate(per_view_errors)
        if max(error[0], error[1]) < MAX_PER_VIEW_ERROR
    ]
    if len(inliers) >= 10 and len(inliers) < len(object_points):
        object_points = [object_points[index] for index in inliers]
        image_points_lidar = [image_points_lidar[index] for index in inliers]
        image_points_camera = [image_points_camera[index] for index in inliers]
        camera_names = [camera_names[index] for index in inliers]
        matched_lidar_names = [matched_lidar_names[index] for index in inliers]
        (
            rms,
            _camera_matrix_1,
            _distortion_1,
            _camera_matrix_2,
            _distortion_2,
            rotation,
            translation,
            _essential,
            _fundamental,
            _rvecs,
            _tvecs,
            _per_view_errors,
        ) = cv2.stereoCalibrateExtended(
            object_points,
            image_points_lidar,
            image_points_camera,
            VIRTUAL_LIDAR_CAMERA_MATRIX.copy(),
            VIRTUAL_LIDAR_DIST_COEFS.copy(),
            camera_matrix.copy(),
            camera_distortion.copy(),
            image_size,
            rotation,
            translation,
            flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
        )

    rotation_raw_to_camera = rotation @ RAW_LIDAR_TO_VIRTUAL_LIDAR
    print(f"Stereo RMS ({len(object_points)} pairs): {rms:.4f} px")
    print(f"R (virtual LiDAR -> camera):\n{rotation}")
    print(f"T (mm):\n{translation}")

    # 6. Generate depth maps
    print("6. Generating depth maps...")
    overlay_directory = results_directory / "depth_overlay"
    views_directory = results_directory / "top_and_side_views"
    overlay_directory.mkdir(parents=True, exist_ok=True)
    views_directory.mkdir(parents=True, exist_ok=True)
    for index, (lidar_name, camera_name) in enumerate(
        zip(matched_lidar_names, camera_names),
        start=1,
    ):
        stem = Path(lidar_name).stem
        print(f"[{index}/{len(matched_lidar_names)}] {lidar_name} <-> {camera_name}")
        lidar_points, _ = read_h5_lidar_file(str(lidar_raw_directory / f"{stem}.h5"))
        gray = cv2.imread(
            str(camera_directory / camera_name),
            cv2.IMREAD_GRAYSCALE,
        )
        if lidar_points is None or gray is None:
            continue
        depth = project_lidar_to_camera_depth(
            lidar_points,
            rotation_raw_to_camera,
            translation,
            camera_matrix,
            camera_distortion,
            gray.shape,
        )
        plot_depth_overlay_on_camera(
            gray,
            depth,
            max_depth_mm=DEPTH_MAX_MM,
            output_path=overlay_directory / f"{stem}.png",
        )
        points_3d, gray_values = depth_to_point_cloud(
            depth,
            gray,
            camera_matrix,
            camera_distortion,
        )
        plot_top_and_side_views(
            points_3d,
            gray_values,
            output_path=views_directory / f"{stem}.png",
        )

    print("Saved image results to outputs/results/")


if __name__ == "__main__":
    main()
