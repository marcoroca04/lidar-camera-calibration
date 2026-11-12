from setuptools import Extension, find_packages, setup

import numpy
from Cython.Build import cythonize


extension = Extension(
    "lidar_camera_calibration.lidar_projection",
    ["src/lidar_camera_calibration/lidar_projection.pyx"],
    include_dirs=[numpy.get_include()],
)

setup(
    name="lidar-camera-calibration",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    ext_modules=cythonize(
        [extension],
        language_level="3",
        build_dir="build/cython",
    ),
)
