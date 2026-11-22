xtrack-tools
============

``xtrack-tools`` provides helpers for xtrack/xsuite workflows on MAD-X sequences: building an xsuite environment that reproduces the MAD-NG exact maps, action-angle initial conditions, turn-by-turn tracking with and without an AC dipole, single-turn kicker tracking, seeded magnet errors, and conversion of xsuite Twiss and monitor data to MAD-NG/OMC3 conventions.

The :doc:`usage` page lists the supported workflows. The :doc:`api/index` pages document the Python objects from their source docstrings.

Python 3.11 or newer and ``xsuite>=0.67.2`` (xtrack 0.118.6 or newer) are required. The package is alpha (0.0.1): the API may change without notice.

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   usage
   api/index
