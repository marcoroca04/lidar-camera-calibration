import numpy as np

CHESSBOARD_SQUARE_SIZE_MM = 29.0
CHESSBOARD_SIZE = (9, 6)
SCALE_FACTOR_LIDAR = 1.0 / 2.0  # Scale factor for downsampling images during chessboard detection
SCALE_FACTOR_CAMERA = 1.0  # Scale factor for downsampling images during camera calibration
# Parameters of the virtual pinhole camera used to rasterize LiDAR points.
IMAGE_STRIDE = 15 # Sample 1 every IMAGE_STRIDE files from Data/rgb to avoid processing all 762 images

# Virtual LiDAR camera parameters
VIRTUAL_LIDAR_IMAGE_HEIGHT = 1000
VIRTUAL_LIDAR_IMAGE_WIDTH = 2000
VIRTUAL_LIDAR_FOCAL_X = 1200.0
VIRTUAL_LIDAR_FOCAL_Y = 1200.0
VIRTUAL_LIDAR_CAMERA_MATRIX = np.array(
    [
        [VIRTUAL_LIDAR_FOCAL_Y, 0.0, VIRTUAL_LIDAR_IMAGE_WIDTH / 2.0 - 0.5],
        [0.0, VIRTUAL_LIDAR_FOCAL_X, VIRTUAL_LIDAR_IMAGE_HEIGHT / 2.0 - 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
VIRTUAL_LIDAR_DIST_COEFS = np.zeros((1, 5), dtype=np.float64)
# Rotates points from the raw LiDAR coordinate frame into the virtual LiDAR camera frame.
RAW_LIDAR_TO_VIRTUAL_LIDAR = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

#Stereocalibration parameters
MAX_PER_VIEW_ERROR = 2.0

# Range of depth values in mm to consider when building the depth map.
DEPTH_MIN_MM = 0.0
DEPTH_MAX_MM = 6000.0


##### Pre calcolated camera calibration parameters (i'ts calculated with 1 every 15 images)
RMS_CAMERA_CALIBRATION = 0.18249096646335075
CAMERA_MATRIX = np.array(
    [
        [1870.1252633078052, 0.0, 1228.9571386396992],
        [0.0, 1868.3876049784535, 986.7390329170499],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
CAMERA_DISTORTION_COEFFICIENTS = np.array(
    [
        -0.12091422956678984,
        0.2161496881990074,
        -0.0008860278969190572,
        0.0006132912918620355,
        -0.23146876104285785,
    ],
    dtype=np.float64,
)