# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Not published to PyPI.

## [0.0.1] - Unreleased

### Changed
- Requires Python >= 3.11 and `xsuite>=0.67.2` (xtrack >= 0.118.6).
- Thick quadrupoles use `mat-kick-mat-exact`; sextupoles, octupoles and multipoles use
  `drift-kick-drift-exact`; all use `yoshida-6` with `num_multipole_kicks` equal to the MAD-NG `nslice`.
- Default `num_multipole_kicks` is 32.

### Fixed
- `run_kicker_track` fires its single kick on the requested turn regardless of the sign of `zeta` (the exciter sample index sat on a sample boundary and the kick was skipped about half the time).
- `xtrack_tools.__all__` lists `get_element_s_centre` (was the non-existent `get_element_s_position`).
- `packaging` declared as a dependency.
