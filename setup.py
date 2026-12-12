import pathlib
import sys

import Cython.Build
import numpy
import setuptools

project_root = pathlib.Path(__file__).resolve().parent
source_root = project_root / "src"
build_root = project_root / "build" / "cython"


def module_name(source_path):
    return ".".join(source_path.relative_to(source_root).with_suffix("").parts)


extensions = [
    setuptools.Extension(
        module_name(source_path),
        [str(source_path)],
        include_dirs=[numpy.get_include()],
    )
    for source_path in sorted(source_root.rglob("*.pyx"))
]

setuptools.setup(
    name="lidar-camera-calibration",
    package_dir={"": str(source_root)},
    packages=setuptools.find_packages(where=str(source_root)),
    install_requires=[
        "numpy",
        "h5py",
        "opencv-python",
        "matplotlib",
    ],
    ext_modules=Cython.Build.cythonize(
        extensions,
        language_level="3",
        build_dir=str(build_root),
    ),
    script_args=sys.argv[1:] or ["build_ext", "--inplace"],
)
