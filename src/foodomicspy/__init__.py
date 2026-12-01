"""
FoodomicsPy
===========

Python tools for foodomics data analysis.
"""

__version__ = "0.1.1"

from . import chemometrics
from . import io
from . import nmr
from . import normalization
from . import plotting
from . import preprocessing
from . import utils


__all__ = [
    "chemometrics",
    "io",
    "nmr",
    "normalization",

    "plotting",
    "preprocessing",
    "utils",
]