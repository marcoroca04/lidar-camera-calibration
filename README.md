# LiDAR-Camera Calibration

This project calibrates a LiDAR sensor against a camera using chessboard
observations. It rasterizes LiDAR scans into reflectivity images, matches
detected chessboards to camera frames by timestamp, estimates camera and
LiDAR-to-camera calibration, and generates depth visualizations.

## Requirements

- Python 3.10 or newer
- Packages: `numpy`, `opencv-python`, `cython`, `h5py`, `matplotlib`, `setuptools`, `tqdm`, and `ipywidgets`
- A C compiler to build the Cython extension
- LiDAR and camera input data in the folders described below

## Setup and run

(Suggested:) Create and activate a virtual environment in the root folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and the tools needed to compile and visualize results:

```bash
python -m pip install -U pip setuptools wheel cython numpy
python -m pip install -e . --no-build-isolation
python -m pip install matplotlib tqdm ipywidgets
```

Compile the Cython module:

```bash
python setup.py
```

`setup.py` discovers and compiles `.pyx` files under `src/`. The compiled
extension is placed alongside the Python package, while generated C files and
build intermediates are stored under `build/cython/` and `build/`.

The script expects these input folders at the project root:

```text
Data/
├── lidar_raw/    # LiDAR scans as timestamp-named .h5 files
└── rgb/          # Camera frames as timestamp-named .png files
```

Each LiDAR HDF5 file must contain `point_cloud` data with columns
`x, y, z, reflectivity` and a `timestamps` dataset. LiDAR and camera filenames
must use numeric timestamps (without extensions) so corresponding frames can
be matched.

Run the script:

```bash
python LidarCameraCalibration.py
```

The script recreates `outputs/lidar_images/`, `outputs/lidar_chessboards/`,
`outputs/camera_chessboards/`, and `outputs/results/` when it starts. Existing
contents in those folders are removed. Results include LiDAR reflectivity
images, chessboard detections, camera/LiDAR depth overlays, and top/side point
cloud views. Calibration values and errors are printed to the terminal.

## Pipeline

1. Read each LiDAR HDF5 scan and project its 3D points into a virtual LiDAR
   image. Apply gamma correction to the reflectivity image and save it.
2. Detect chessboard corners in LiDAR images.
3. Match LiDAR scans to camera frames using their timestamps, then detect
   corresponding camera chessboards.
4. Calibrate the camera from sampled camera frames.
5. Estimate the LiDAR-to-camera stereo calibration from matched chessboard
   observations.
6. Project LiDAR points into camera depth maps and save overlay and point-cloud
   visualizations.

## Project structure

```text
.
├── LidarCameraCalibration.py       # Main pipeline entry point
├── report.pdf                      # Report on methodology and results
├── setup.py                        # Package and Cython extension build config
├── Data/                           # Local input data
├── outputs/                        # Generated images and results
├── build/                          # Cython and compiler build intermediates
└── src/lidar_camera_calibration/   # Calibration implementation
    ├── chessboard.py               # Chessboard detection and geometry
    ├── constants.py                # Calibration and projection parameters
    ├── data.py                     # HDF5 reading and timestamp helpers
    ├── lidar_projection.pyx        # Cython LiDAR-to-image projection
    ├── lidar_projection.pyi        # Type information for the extension
    ├── matching.py                 # Timestamp-based camera/LiDAR matching
    ├── paths.py                    # Project-root discovery
    └── visualization.py            # Gamma correction and visualizations
```

