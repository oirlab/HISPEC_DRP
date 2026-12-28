===================
Wavelength Solution
===================

The wavelength solution is a single 2D Chebyshev polynomial in detector pixel and echelle order; :math:`m\lambda(pixel, order)`. This parametrization is used for the laser frequency comb (LFC), the hollow cathode lamp (HCL) and the gas cell. The LFC and HCL fit it to line positions measured with :doc:`emission_line_fitting`, while the gas cell fits it by forward modeling the whole spectrum (see :doc:`gascell_wavesol`).

Model
-----

The polynomial describes the product of the echelle order :math:`m` and the wavelength :math:`\lambda`, since the grating equation makes :math:`m\lambda` a smooth function of the diffraction angle. At pixel :math:`x` in order :math:`m`,

.. math::

   \lambda(x, m) = \frac{1}{m} \sum_{i=0}^{N_x} \sum_{j=0}^{N_m} c_{ij}\, T_i(\tilde{x})\, T_j(\tilde{m}),

where :math:`T_k` is the Chebyshev polynomial of the first kind of degree :math:`k`, and :math:`N_x` and :math:`N_m` are the degrees within and between orders. The pixel and order are mapped to :math:`[-1, 1]` with

.. math::

   \tilde{v} = \frac{2v - (v_\mathrm{min} + v_\mathrm{max})}{v_\mathrm{max} - v_\mathrm{min}},

where the bounds are fixed by the detector and the spectrograph rather than by the fitted data. The pixel bounds are :math:`(-10,\ N_\mathrm{cols} - 1 + 10)`, and the order bounds are the full order range of the spectrograph padded by 1 on each side. Because the bounds are the same for every fit, coefficients (``cheb_coeffs_fib#``) from different fits can be compared directly, and the bounds are not stored (see :func:`~hispecdrp.primitives.wavesol.wavesol_cheb2d_primitive.wavesol_norm_bounds`).

The default polynomial degree describing pixel position is :math:`N_x = 6` for the LFC, the etalon and the gas cell, and :math:`N_x = 5` for the HCL.

The default polynomial degree describing order is :math:`N_m = 4` for the HCL. For the LFC, the etalon and the gas cell it is determined from the number of fitted orders. Fits with 1, 2, 3, 4 and 5 orders use degrees 0, 1, 2, 3 and 3. Fits with 6 or more orders use the degree below, which gives 6 for 10 orders and is capped at 10. For the LFC, the etalon and the HCL, the degree is also never allowed to exceed :math:`N_\mathrm{orders} - 1`, the most the orders can constrain. The gas cell has no such cap.

.. math::

   N_m = \min\left(\operatorname{round}\left(6\, \frac{\ln N_\mathrm{orders}}{\ln 10}\right),\ 10\right).

Fitting to Lines (LFC and HCL)
------------------------------

Each fitted line :math:`k` (see :doc:`emission_line_fitting`) gives a centroid :math:`x_k` in order :math:`m_k`, a known wavelength :math:`\lambda_k` and a centroid uncertainty in wavelength :math:`\sigma_k`. The coefficients minimize

.. math::

   \chi^2 = \sum_k w_k \left( m_k \lambda_k - \sum_{ij} c_{ij}\, T_i(\tilde{x}_k)\, T_j(\tilde{m}_k) \right)^2,

with :math:`w_k = 1/(m_k \sigma_k)^2`, the inverse variance of :math:`m_k \lambda_k` (or uniform weights). This is linear in :math:`c_{ij}` and is solved with weighted linear least squares. The fit is then iterated with outlier rejection. With residuals :math:`\Delta\lambda_k = \lambda_k - \lambda(x_k, m_k)`, each line's normalized residual is :math:`r_k = m_k\, \Delta\lambda_k \sqrt{w_k}`, which is :math:`\Delta\lambda_k / \sigma_k` with the default weights. With :math:`\Delta v_k = c\,\Delta\lambda_k / \lambda_k`, a line is kept if

.. math::

   |r_k| < \kappa\, \sigma_r \quad \text{and} \quad |\Delta v_k| < v_\mathrm{max},

where :math:`\sigma_r` is 1.4826 times the median absolute deviation of :math:`r_k` over the lines kept in the previous iteration, and :math:`\kappa = 4` by default. The velocity cut is :math:`v_\mathrm{max} = 1000` m/s by default for the LFC; the HCL has no velocity cut by default. The iteration stops when the set of kept lines no longer changes, or after 100 iterations.

Documentation
-------------

The fit to lines is done by :class:`~hispecdrp.primitives.wavesol.wavesol_cheb2d_primitive.CalculateChebyshev2DWLSPrimitive`.
