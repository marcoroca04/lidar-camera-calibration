import h5py
import numpy as np
from typing import Union

def file_name_to_ts(file_name: str) -> int:
    """
    This function get a file name such as "1773333461453568.h5" or "1773333465092018.png" and return
    just the timestamp (it drops the file extension) as integer (1773333461453568 and 1773333465092018).
    """
    return int(file_name.split(".")[0])

def read_h5_lidar_file(h5_file_path: str) -> tuple[Union[np.ndarray, None], Union[np.ndarray, None]]:
    """
    This function takes an h5 file path and return the point_cloud and the timestamps
    written inside that as a Tuple of np.ndarray.
    """
    try:
        with h5py.File(h5_file_path, 'r') as f:
            points = f['point_cloud'] # shape (N, 4) → x, y, z, reflectivity
            timestamps = f['timestamps'] # shape (N,) → t

            if not isinstance(points, h5py.Dataset) or not isinstance(timestamps, h5py.Dataset):
                print(f"Warning: Unexpected H5 format in {h5_file_path}, skipping!")
                return None, None
            
            return points[:], timestamps[:]
    except Exception as e:
        print(f"Warning: Unable to read {h5_file_path}, skipping! [{e}]")
        return None, None