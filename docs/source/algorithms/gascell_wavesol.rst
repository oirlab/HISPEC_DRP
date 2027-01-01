============================
Gas Cell Wavelength Solution
============================

The gas cell wavelength solution is the 2D Chebyshev polynomial described in :doc:`wavesol`, fit by forward modeling the whole gas cell spectrum rather than by fitting line positions.

Forward Model
-------------

The gas cell spectrum is fit with a forward model of the FTS transmission :math:`F_\mathrm{FTS}(\lambda)`, the product of the transmissions of all gas cells. The model is built on a pixel grid oversampled by a factor :math:`O`, with samples :math:`s` at pixel coordinates :math:`x_s`. The FTS spectrum is an instantaneous flux density, so it is evaluated at :math:`\lambda(x_s, m)` by linear interpolation. It is then convolved with the Gaussian LSF :math:`K` and sampled at the pixel centers, and multiplied by a per-order continuum:

.. math::

   M(x, m) = C_m(x)\, \Big[ K * F_\mathrm{FTS}\big(\lambda(x_s, m)\big) \Big](x), \qquad C_m(x) = \sum_{q=0}^{N_c} a_{mq}\, T_q(\tilde{x}).

The continuum absorbs the residual continuum of the blaze-corrected spectrum, so it is a low-degree polynomial (:math:`N_c = 2` by default).

The FTS spectrum is already broadened by the FTS resolution :math:`\Delta\sigma`, which is fixed in wavenumber (:math:`0.0056` cm\ :sup:`-1` for the bundled scans). It is treated as the FWHM of a Gaussian, so the LSF is narrowed in quadrature:

.. math::

   \mathrm{FWHM}_K^2 = \mathrm{FWHM}_\mathrm{LSF}^2 - \mathrm{FWHM}_\mathrm{FTS}^2, \qquad \mathrm{FWHM}_\mathrm{FTS} = 10^{-4}\, \lambda^2\, \Delta\sigma,

with :math:`\lambda` in microns and :math:`\Delta\sigma` in cm\ :sup:`-1`. Within each order, :math:`\mathrm{FWHM}_\mathrm{FTS}` is approximated as linear in pixel.

Fitting
-------

All orders are fit at once by minimizing

.. math::

   \chi^2 = \sum_{m, x} \left( \frac{D(x, m) - M(x, m)}{\sigma(x, m)} \right)^2

over :math:`c_{ij}` and :math:`a_{mq}` with Levenberg-Marquardt, where :math:`D` is the data and :math:`\sigma` its uncertainty. The fit starts from a least-squares fit of the polynomial to the input wavelength solution. The convolution is linear and its kernels do not depend on the parameters, so the Jacobian is analytic:

.. math::

   \frac{\partial M(x, m)}{\partial c_{ij}} = C_m(x)\, \frac{T_j(\tilde{m})}{m} \Big[ K * \big( F_\mathrm{FTS}'(\lambda(x_s, m))\, T_i(\tilde{x}_s) \big) \Big](x),

where :math:`F_\mathrm{FTS}'` is the slope of the linear interpolant.

Documentation
-------------

The fit is done by :class:`~hispecdrp.primitives.wavesol.gascell_wavesol_primitive.FitGasCellWavesolPrimitive`.
