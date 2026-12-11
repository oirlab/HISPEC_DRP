# Atmosphere models

Mauna Kea models from Gemini Observatory (https://www.gemini.edu/sciops/ObsProcess/obsConstraints/atm-models/). Cite Lord (1992) and acknowledge Gemini Observatory.

- `mktrans_zm_10_10.dat`: zenith transmission; wavelength (µm) and transmission. The default telluric model in `telluric_correction/telluric_models.py`.
- `mk_skybg_zm_1.0_1.0_ph.dat`: sky background; wavelength (nm) and photons/s/m²/arcsec²/nm. Used only for simulations, through `primitives/utils/sky.py`, which converts to microns.
