====================
Process LFC Pipeline
====================

Overview
--------

Process the level 1 (1D uncalibrated spectra) laser frequency comb (LFC) data to generate a wavelength calibration model and line spread function (LSF) model.

**Class**: :py:class:`~hispecdrp.pipelines.calibration.process_lfc_pipeline.ProcessLFCPipeline`


Primitives
----------

For each group of fibers, the pipeline coadds the spectra, corrects the blaze, fits the LFC lines (see :doc:`../algorithms/emission_line_fitting`), fits the 2D Chebyshev wavelength solution (see :doc:`../algorithms/wavesol`) and registers it, and then fits the Gaussian LSF and registers it.

Documentation
-------------

.. autoclass:: hispecdrp.pipelines.calibration.process_lfc_pipeline.ProcessLFCPipeline
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index: