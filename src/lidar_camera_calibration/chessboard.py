import cv2
import numpy as np

from lidar_camera_calibration.constants import CHESSBOARD_SIZE, SCALE_FACTOR


# • Kernel & Filter Size Matching: Functions like OpenCV's corner detector use fixed-size neighborhood kernels. On very large, high-resolution images, the physical pixels making up a chessboard square or corner are much larger than these fixed kernels, causing the filter to miss the broader intersection pattern.
# • Noise and Blur Reduction: Down-sampling acts as a low-pass filter, smoothing out high-frequency sensor noise, minor texture artifacts, or slight camera blur that might otherwise break edge or gradient calculations.
# • Computational Speed: Smaller images drastically reduce the number of pixels and parameter space the algorithm has to search through (such as in Hough transforms or contour grouping), speeding up processing time.
def detect_chessboard_corners(
    image: np.ndarray,
    pattern_size: tuple[int, int] = CHESSBOARD_SIZE,
    scale: float = SCALE_FACTOR,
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
        # cv2.resize maps the center of pixel j of the small image to (j + 0.5) / scale - 0.5 in the original
        # image (pixel centers are at integer coordinates), and with fx/fy it uses exactly `scale`, not the
        # ratio of the (rounded) image sizes.
        corners[..., 0] = (corners[..., 0] + 0.5) / scale - 0.5
        corners[..., 1] = (corners[..., 1] + 0.5) / scale - 0.5
        
    return found, corners