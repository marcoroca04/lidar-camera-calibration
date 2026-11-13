import h5py
import numpy as np


def file_name_to_ts(file_name: str) -> int:
    """
    This function get a file name such as "1773333461453568.h5" or "1773333465092018.png" and return
    just the timestamp (it drops the file extension) as integer (1773333461453568 and 1773333465092018).
    """
    # Sensor timestamps are stored in the filename without the extension.
    return int(file_name.split(".")[0])

def read_h5_lidar_file(h5_file_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    This function takes an h5 file path and return the point_cloud and the timestamps
    written inside that as a Tuple of np.ndarray.
    """
    try:
        with h5py.File(h5_file_path, "r") as file:
            points = file["point_cloud"][:]
            timestamps = file["timestamps"][:]
    except OSError as error:
        print(f"Warning: Unable to open {h5_file_path}, skipping! [{error}]")
        return None, None
    except KeyError as error:
        print(f"Warning: Missing dataset in {h5_file_path}, skipping! [{error}]")
        return None, None

    if points.ndim != 2 or points.shape[1] != 4:
        print(f"Warning: Invalid point cloud shape in {h5_file_path}, skipping!")
        return None, None
    if timestamps.ndim != 1 or timestamps.shape[0] != points.shape[0]:
        print(f"Warning: Invalid timestamp data in {h5_file_path}, skipping!")
        return None, None

    return points, timestamps