import cv2
import numpy as np

from lidar_camera_calibration.constants import CHESSBOARD_SIZE

def exp_op(p_in,r):
    normalized = p_in.astype(np.float32) / 255.0
    return np.clip(255.0 * normalized**r, 0, 255).astype(np.uint8)

def selective_impulse_median(image, iterations):
    """Replace only impulse pixels (0/255) with a local median."""
    impulse_mask = (image == 0) | (image == 255)
    repaired = image.copy()

    for _ in range(iterations):
        median = cv2.medianBlur(repaired, 3)
        repaired[impulse_mask] = median[impulse_mask]

    return repaired

def detect_chessboard_corners(
    image: np.ndarray,
    pattern_size: tuple[int, int] = CHESSBOARD_SIZE,
) -> tuple[bool, np.ndarray | None]:
    """Detect chessboard inner corners in a grayscale LiDAR image."""
    if image.ndim != 2:
        raise ValueError("image must be a single-channel grayscale image")

    found, corners = cv2.findChessboardCornersSB(
        image,
        pattern_size,
        flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE
    )
    return found, corners

def detect_chessboard_corners_scale(
    image: np.ndarray,
    pattern_size: tuple[int, int] = CHESSBOARD_SIZE,
    scale: float = 1/3,
) -> tuple[bool, np.ndarray | None]:
    """Detect chessboard inner corners in a grayscale image."""
    detection_image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE

    found, corners = cv2.findChessboardCornersSB(
        detection_image,
        pattern_size,
        flags=flags,
    )
    if found and corners is not None:
        scale_x = detection_image.shape[1] / image.shape[1]
        scale_y = detection_image.shape[0] / image.shape[0]
        corners[..., 0] /= scale_x
        corners[..., 1] /= scale_y
        
    return found, corners