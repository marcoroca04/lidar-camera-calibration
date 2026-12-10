import numpy as np

R_EXP_OP = 0.75 # Exponent for the exponential operator used to enhance LiDAR reflectivity images.
CHESSBOARD_SQUARE_SIZE_MM = 29.0
CHESSBOARD_SIZE = (9, 6)
SCALE_FACTOR_LIDAR = 1.0 / 2.0  # Scale factor for downsampling images during chessboard detection
SCALE_FACTOR_CAMERA = 1.0  # Scale factor for downsampling images during camera calibration
# Parameters of the virtual pinhole camera used to rasterize LiDAR points.
IMAGE_STRIDE = 15 # Sample 1 every IMAGE_STRIDE files from Data/rgb to avoid processing all 762 images

# Virtual LiDAR camera parameters
VIRTUAL_LIDAR_IMAGE_HEIGHT = 1000
VIRTUAL_LIDAR_IMAGE_WIDTH = 1500
VIRTUAL_LIDAR_FOCAL_X = 1200.0
VIRTUAL_LIDAR_FOCAL_Y = 1200.0
VIRTUAL_LIDAR_CAMERA_MATRIX = np.array( #Check if this is correct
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
MAX_PER_VIEW_ERROR = 1.2

# Range of depth values in mm to consider when building the depth map.
DEPTH_MIN_MM = 0.0
DEPTH_MAX_MM = 6000.0