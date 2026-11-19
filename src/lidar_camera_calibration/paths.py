from pathlib import Path


def find_project_root() -> Path:
    """Find the project directory containing the input data folders."""
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "Data/lidar_raw").is_dir() and (
            candidate / "Data/rgb"
        ).is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not find Data/lidar_raw and Data/rgb from the current directory"
    )
