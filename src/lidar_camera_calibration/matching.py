import numpy as np

from lidar_camera_calibration.data import file_name_to_ts


def find_camera_candidates(
    lidar_file_name: str,
    lidar_timestamps: np.ndarray,
    camera_file_names: list[str],
) -> list[str]:
    """Return camera frames in a LiDAR scan, ordered from midpoint outward."""
    if lidar_timestamps.size == 0:
        return []

    lidar_start_us = file_name_to_ts(lidar_file_name)
    lidar_duration_us = (
        int(lidar_timestamps[-1]) - int(lidar_timestamps[0])
    ) / 1_000
    lidar_end_us = lidar_start_us + lidar_duration_us
    lidar_mid_us = (lidar_start_us + lidar_end_us) / 2.0
    candidates = [
        file_name
        for file_name in camera_file_names
        if lidar_start_us <= file_name_to_ts(file_name) <= lidar_end_us
    ]
    return sorted(
        candidates,
        key=lambda name: abs(file_name_to_ts(name) - lidar_mid_us),
    )
