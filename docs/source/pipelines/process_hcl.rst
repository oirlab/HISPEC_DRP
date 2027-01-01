====================
Process HCL Pipeline
====================

Overview
--------

Process the level 1 (1D uncalibrated spectra) hollow cathode lamp (HCL) data to generate a wavelength calibration model.

**Class**: :py:class:`~hispecdrp.pipelines.calibration.process_hcl_pipeline.ProcessHCLPipeline`


Primitives
----------

For each group of fibers, the pipeline coadds the spectra, corrects the blaze, fits the HCL lines (see :doc:`../algorithms/emission_line_fitting`), and fits the 2D Chebyshev wavelength solution (see :doc:`../algorithms/wavesol`) and registers it.

Documentation
-------------

.. autoclass:: hispecdrp.pipelines.calibration.process_hcl_pipeline.ProcessHCLPipeline
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:
