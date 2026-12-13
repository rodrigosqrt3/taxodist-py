"""Optional C accelerator for the pairwise distance kernel.

The extension is declared ``optional=True``: when no compiler is available
(or the build fails) the installation still succeeds and taxodist uses its
pure NumPy implementation.
"""
from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "taxodist._pairwise",
            sources=["taxodist/_pairwise.c"],
            optional=True,
        )
    ]
)
