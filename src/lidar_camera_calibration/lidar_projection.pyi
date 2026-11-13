import numpy as np
import numpy.typing as npt

def lidar_point_to_image(
    points: npt.NDArray[np.int32],
    H: int,
    W: int,
    focal_x: float,
    focal_y: float,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int32]]: ...
