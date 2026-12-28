==================
Process Fiberflats
==================

Overview
--------

**Input:** Level 0 fiberflat data (2D rate maps). Each fiberflat must have only a single fiber illuminated within an exposure. Different fibers are grouped together and coadded.

**Cal. Outputs:** Trace positions calibration, trace profile calibration, and 1D fiberflat calibration for blaze correction.

Calibration pipeline to generate the trace position, trace profile and fiberflat calibration files from level 0 fiberflat data.
It coadds the frames of each fiber, fits the trace positions and profiles, extracts each fiber's coadded frame, sets its initial wavelength solution, and makes the fiberflat from the extracted spectra.

Documentation
-------------

.. autoclass:: hispecdrp.pipelines.calibration.process_fiberflats_pipeline.ProcessFiberflatsPipeline
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index: