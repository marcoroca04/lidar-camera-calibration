from pathlib import Path

import cv2
import numpy as np

from lidar_camera_calibration.chessboard import build_chessboard_points
from lidar_camera_calibration.constants import (
    MAX_PER_VIEW_ERROR,
    RAW_LIDAR_TO_VIRTUAL_LIDAR,
    VIRTUAL_LIDAR_CAMERA_MATRIX,
    VIRTUAL_LIDAR_DIST_COEFS,
)


def main():
    camera_intrinsics_path = Path("outputs/camera_calibration/calibration.npz")
    camera_detection_path = Path("outputs/camera_chessboards/detections.npz")
    lidar_detection_path = Path("outputs/lidar_chessboards/detections.npz")
    output_path = Path("outputs/calibration/lidar_to_camera_extrinsics.npz")

    for path in [camera_intrinsics_path, camera_detection_path, lidar_detection_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    with np.load(camera_intrinsics_path) as intrinsics:
        camera_matrix = intrinsics["camera_matrix"]
        camera_distortion = intrinsics["dist_coefs"]

    with np.load(camera_detection_path) as camera_data:
        camera_file_names = camera_data["file_names"]
        lidar_file_names = camera_data["lidar_file_names"]
        camera_corners = camera_data["corners"]
        camera_image_size = camera_data["image_size"]

    with np.load(lidar_detection_path) as lidar_data:
        all_lidar_names = lidar_data["file_names"]
        all_lidar_corners = lidar_data["corners"]
        lidar_data["image_size"]

    # Map each LiDAR filename to its 2D corners so pairs align with camera_data["lidar_file_names"]
    lidar_corners_by_name = {
        str(name): corners.reshape(-1, 2).astype(np.float32)
        for name, corners in zip(all_lidar_names, all_lidar_corners)
    }
    imagePoint_lidar = [lidar_corners_by_name[str(name)] for name in lidar_file_names]
    imagePoint_camera = [
        corners.reshape(-1, 2).astype(np.float32) for corners in camera_corners
    ]

    pattern_points = build_chessboard_points()
    objectPoints = [pattern_points for _ in range(len(imagePoint_lidar))]
    imageSize = (int(camera_image_size[0]), int(camera_image_size[1]))

    # Compute the extrinsic parameters of the LiDAR with respect to the virtual LiDAR camera
    lidar_success, R_LIDAR, T_LIDAR = cv2.solvePnP(
        pattern_points,
        imagePoint_lidar[0],
        VIRTUAL_LIDAR_CAMERA_MATRIX,
        VIRTUAL_LIDAR_DIST_COEFS,
    )
    if not lidar_success:
        raise RuntimeError("Failed to solve PnP for LiDAR")
    G_LIDAR = np.eye(4, dtype=np.float64)
    G_LIDAR[:3, :3], _ = cv2.Rodrigues(R_LIDAR)
    G_LIDAR[:3, 3] = T_LIDAR.flatten()

    camera_success, R_CAMERA, T_CAMERA = cv2.solvePnP(
        pattern_points,
        imagePoint_camera[0],
        camera_matrix,
        camera_distortion,
    )
    if not camera_success:
        raise RuntimeError("Failed to solve PnP for Camera")
    G_CAMERA = np.eye(4, dtype=np.float64)
    G_CAMERA[:3, :3], _ = cv2.Rodrigues(R_CAMERA)
    G_CAMERA[:3, 3] = T_CAMERA.flatten()

    # G = G_CAMERA @ G_LIDAR^-1
    G_INIT = G_CAMERA @ np.linalg.inv(G_LIDAR)

    R = np.ascontiguousarray(G_INIT[:3, :3], dtype=np.float64)
    T = np.ascontiguousarray(G_INIT[:3, 3:4], dtype=np.float64)

    ## STEREO CALIBRATION
    (
        rms,
        _cameraMatrix1,
        _distCoeffs1,
        _cameraMatrix2,
        _distCoeffs2,
        R,
        T,
        _E,
        _F,
        _rvecs,
        _tvecs,
        perViewErrors,
    ) = cv2.stereoCalibrateExtended(
        objectPoints,
        imagePoint_lidar,
        imagePoint_camera,
        VIRTUAL_LIDAR_CAMERA_MATRIX.copy(),
        VIRTUAL_LIDAR_DIST_COEFS.copy(),
        camera_matrix.copy(),
        camera_distortion.copy(),
        imageSize,
        R,
        T,
        flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
    )

    # Filter out noisy pairs using perViewErrors and re-calibrate on clean inliers
    inliers = [
        i
        for i, err in enumerate(perViewErrors)
        if max(err[0], err[1]) < MAX_PER_VIEW_ERROR
    ]
    if len(inliers) >= 10 and len(inliers) < len(objectPoints):
        objectPoints = [objectPoints[i] for i in inliers]
        imagePoint_lidar = [imagePoint_lidar[i] for i in inliers]
        imagePoint_camera = [imagePoint_camera[i] for i in inliers]
        camera_file_names = camera_file_names[inliers]
        lidar_file_names = lidar_file_names[inliers]

        (
            rms,
            _cameraMatrix1,
            _distCoeffs1,
            _cameraMatrix2,
            _distCoeffs2,
            R,
            T,
            _E,
            _F,
            _rvecs,
            _tvecs,
            perViewErrors,
        ) = cv2.stereoCalibrateExtended(
            objectPoints,
            imagePoint_lidar,
            imagePoint_camera,
            VIRTUAL_LIDAR_CAMERA_MATRIX.copy(),
            VIRTUAL_LIDAR_DIST_COEFS.copy(),
            camera_matrix.copy(),
            camera_distortion.copy(),
            imageSize,
            R,
            T,
            flags=cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_USE_EXTRINSIC_GUESS,
        )

    R_raw_to_cam = R @ RAW_LIDAR_TO_VIRTUAL_LIDAR

    print(f"Stereo RMS ({len(objectPoints)} pairs): {rms:.4f} px")
    print(f"R (virtual LiDAR -> camera):\n{R}")
    print(f"T (mm):\n{T}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        rms=np.array(rms),
        R=R,
        T=T,
        R_raw_to_cam=R_raw_to_cam,
        camera_matrix=camera_matrix,
        dist_coefs=camera_distortion,
        lidar_camera_matrix=VIRTUAL_LIDAR_CAMERA_MATRIX,
        lidar_dist_coefs=VIRTUAL_LIDAR_DIST_COEFS,
        per_view_errors=perViewErrors,
        camera_file_names=camera_file_names,
        lidar_file_names=lidar_file_names,
    )
    print(f"Saved extrinsics to: {output_path}")


if __name__ == "__main__":
    main()
