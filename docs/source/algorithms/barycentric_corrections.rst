=======================
Barycentric Corrections
=======================

The barycentric correction removes the motion of the observatory relative to the solar system barycenter from a measured RV. :class:`~hispecdrp.primitives.barycenter_correction.barycorr_primitive.BarycenterCorrectionPrimitive` computes it with ``barycorrpy`` (Kanodia & Wright 2018, RNAAS 2, 4, https://doi.org/10.3847/2515-5172/aaa4b7), which implements the 1 cm/s algorithm of Wright & Eastman (2014, PASP 126, 838, https://doi.org/10.1086/678541).

In its current implementation, one correction is computed for the whole exposure, at its mid-point ``meta.mjd_mid`` (MJD, UTC), with the DE430 ephemeris. The result goes into the ``barycorr_fib*`` table (``MJDUTC``, ``MBJD``, ``BERV``) of each fiber whose ``meta.object_fiber<N>`` is ``"SCIENCE"``, or of each fiber in ``do_fibers`` when that is given, and into ``meta.target_barycentric_velocity`` (m/s), which :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` reads as ``vel_bc``.

When ``meta.target_barycentric_velocity`` is already set, for example by the simulators, that value is kept and ``barycorrpy`` is not called.

Stellar Targets
---------------

All the star's astrometric parameters are passed to ``barycorrpy``, in a :class:`~hispecdrp.primitives.barycenter_correction.barycenter_corr.BarycorrpyStarData` built from the Gaia metadata by :func:`~hispecdrp.primitives.barycenter_correction.barycenter_corr.get_barycorrpy_star_data`: RA, Dec, epoch (Julian years, 2016.5 when unset, converted to the Julian Date ``barycorrpy`` takes), proper motions, parallax and systemic RV (km/s converted to m/s). Missing proper motions, parallax and RV are set to 0.

The velocity is ``get_BC_vel`` with ``zmeas=0`` and ``predictive=False``. ``barycorrpy`` returns the barycenter-corrected velocity :math:`v_\mathrm{true} = c\,z_\mathrm{true}` of Wright & Eastman (2014), with

.. math::

   1 + z_\mathrm{true} = (1 + z_B)(1 + z_\mathrm{meas}),

so with :math:`z_\mathrm{meas} = 0` it returns :math:`v_\mathrm{BERV} = c\,z_B`. The correction is multiplicative in :math:`1 + z`, not a velocity to be subtracted, which is why the CCF (see :doc:`stellar_rvs_ccf`) divides the mask wavelengths by :math:`1 + v_\mathrm{BERV}/c`. The time stamp ``MBJD`` is the BJD_TDB from ``JDUTC_to_BJDTDB`` minus 2400000.5.

Solar RVs and Heliocentric Corrections
--------------------------------------

The target is treated as the Sun when ``solar=True``, or, when ``solar`` is None, when ``meta.target_name`` contains "sun" or "solar". No stellar parameters are passed. ``get_BC_vel`` with ``SolSystemTarget='Sun'`` and ``predictive=True`` returns :math:`c\,z_\mathrm{pred}`, the redshift a noiseless instrument at the observatory would measure for a quiet Sun (Wright & Kanodia 2020, PSJ 1, 38, https://doi.org/10.3847/PSJ/ababa4). It includes the observatory's motion, the Sun's motion from the planets (mostly Jupiter, about 10 m/s), the gravitational redshift of the Sun's surface (about 636 m/s) and that of the Earth and the Sun at the observatory. The barycentric velocity is

.. math::

   1 + \frac{v_\mathrm{BERV}}{c} = \frac{1}{1 + z_\mathrm{pred}},

so that the CCF, used in the same way as for a star, gives an RV of zero for a quiet Sun. The RV that remains is the Sun's own: activity, and the convective blueshift that ``barycorrpy`` leaves out. With ``predictive=False`` (:math:`z_B`), the RV would keep the planets' reflex motion and the gravitational redshift. The time stamp is the heliocentric HJD_TDB from ``JDUTC_to_HJDTDB``, minus 2400000.5, and is stored in the same ``MBJD`` column.
