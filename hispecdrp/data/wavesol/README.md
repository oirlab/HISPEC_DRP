# Wavelength solution files

## B0215.HISPEC.gascells.JPL-FTS.h5

Transmission spectra of the HISPEC gas cells, measured with the Bruker IFS-125HR Fourier transform spectrometer at JPL.

- Session B0215: the "a" scan of each cell and the no-cell scan, from 3800 to 8000 cm⁻¹ (1.25–2.63 µm).
- Resolution 0.0056 cm⁻¹ (R ≈ 1.07M at 6000 cm⁻¹, limited in practice by each gas's Doppler width).
- `wavelength`: vacuum wavelengths in microns (1e4 / wavenumber), shared by all scans; 1,115,083 points.
- `cells/N2O` (228 Torr), `cells/CO2` (76 Torr), `cells/CH4+H2O` (76 + 20 Torr) and `cells/NH3` (76 Torr): transmission of each 18.75 cm cell, ratioed to a background scan and baseline-corrected.
- `noCell`: the no-cell scan, processed the same way.
- All scans contain features from residual H2O in the FTS chamber. The N2O cells also hold a little H2O.
- The file attributes hold the full instrument setup and the original JPL readme.

Read with `read_gascell_fts` in `hispecdrp/primitives/wavesol/gascell_utils.py`.

## HCL_lines_nir.txt

Uranium hollow cathode lamp line list from Redman et al., "The Infrared Spectrum of Uranium Hollow Cathode Lamps from 850 nm to 4000 nm" (ApJS), in CDS machine-readable format.

- 11,956 lines from 833 to 4405 nm: U I (9159), U II (1154), unidentified (1243, likely uranium), Ar (338) and Ne (62).
- Columns: wavenumber (cm⁻¹), wavelength (nm), relative photon flux, species, upper and lower levels, and a note (`bl` for lines blended at the FTS resolution).

Read with `_read_linelist` in `hispecdrp/primitives/line_fitting/fit_hcl_lines_primitive.py`. Used by `FitHCLLinesPrimitive` and the simulated HCL frames in `hispecdrp/simulations/simulate_cals.py`.
