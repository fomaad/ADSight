"""Build script for geometry_accel C++ extension module."""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "geometry_accel",
        ["src/geometry_accel.cpp"],
        extra_compile_args=["-O3", "-march=native"],
        language="c++",
    ),
]

setup(
    name="geometry_accel",
    version="0.1.0",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
