from Cython.Build import cythonize
import numpy as np
from setuptools import Extension, setup


_ramp = "hispecdrp/primitives/ramp_fitting"

extensions = [
    Extension(
        name="hispecdrp.primitives.ramp_fitting.fitramp_cython_Brandt",
        sources=[f"{_ramp}/fitramp_cython_Brandt.pyx"],
        include_dirs=[np.get_include()],
    ),
]

setup(
    ext_modules=cythonize(
        extensions,
        language_level=3,
    ),
)
