import logging

from numba import njit, prange
import numpy as np

from ... import datamodels
from ...datamodels import DataModel
from ...datamodels.dqflags import DQ_FLAGS
from ..base_primitive import BasePrimitive
from ..utils.array_utils import bitwise_or_reduce_uint32
from ..utils.stats import biweight_location, biweight_midvariance, get_noiseless_errors


logger = logging.getLogger(__name__)

__all__ = ["CoaddFramesPrimitive", "coadd_frames"]


DO_NOT_USE = DQ_FLAGS["DO_NOT_USE"]


class CoaddFramesPrimitive(BasePrimitive):
    """
    Coadd multiple level 0 (rate maps) frames of the same kind to increase signal-to-noise.
    Works on darks and flats calibration models too.

    An ancestor FITS extension is created to include the list of filenames that were combined.

    This primitive combines input data products using a weighted average (if mean_calc = 'wmean'),
    where the weights are given by the inverse variances
    (1 / model.err^2). The output error and variance arrays are computed
    using the corresponding weighted standard error. Data quality (DQ)
    flags from all inputs are propagated to the output using a bitwise OR.

    Parameters
    ----------
    input : list[str or DataModel] or dict[str, str or DataModel] or L0Model
        Input files or data models to coadd. Inputs may be provided as a list
        or as a dictionary; when a dictionary is given, each group of inputs
        is coadded separately.
    suffix : str or None, optional
        Suffix to append to the output filename. Default is ``'coadded'``.
    do_sigma_clip : bool, optional
        Whether to reject outlying frames at each pixel with iterative sigma clipping
        before coadding. Clipping runs only when there are more than 3 frames. Default is False.
    sigma_thresh_low : float or None, optional
        The number of standard deviations below the biweight location at which a value is
        rejected. If None, no low values are rejected. Default is 5.0.
    sigma_thresh_high : float or None, optional
        The number of standard deviations above the biweight location at which a value is
        rejected. If None, no high values are rejected. Default is 5.0.
    min_keep : int or float, optional
        The fewest frames sigma clipping keeps at each pixel. A value below 1 is a fraction
        of the number of frames. Default is 3.
    mean_calc : str, optional
        Method for calculating the output data values. Currently, only
        ``'wmean'`` (weighted mean) is implemented.
    err_calc : str, optional
        Method for calculating the output error and variance. Currently,
        only ``'wse'`` (weighted standard error) is implemented.

    Returns
    -------
    output : DataModel or dict[str, DataModel]
        Coadded data model(s) with propagated errors and data quality flags.
        If the input was provided as a dictionary, a dictionary of coadded
        models is returned.
    """

    PARAMETERS = {
        "suffix": "coadded",
        "output_model": None,
        "do_sigma_clip": False,
        "sigma_thresh_low": 5.0,
        "sigma_thresh_high": 5.0,
        "min_keep": 3,
        "mean_calc": "wmean",
        "err_calc": "wse",
    }

    def _perform(self):

        # Make sure input is a list of models
        if isinstance(self.dataset, (str, datamodels.DataModel)):
            logger.warning("Input is a single model or path, returning without coadding.")
            self.run = False
            return dict(output=self.dataset)

        # Group by fiber illumination pattern
        if isinstance(self.dataset, dict):
            input_grouped = self.dataset
        else:
            input_grouped = datamodels.group_by_fiber_combination(self.dataset)

        # Coadd each group separately
        outputs = []
        for key, group in input_grouped.items():
            logger.info(
                f"Coadding group {key} ({len(group)} frames):\n"
                + "\n".join([str(i) for i in group]),
            )

            output = coadd_frames(
                group,
                do_sigma_clip=self.do_sigma_clip,
                sigma_thresh_low=self.sigma_thresh_low,
                sigma_thresh_high=self.sigma_thresh_high,
                min_keep=self.min_keep,
                mean_calc=self.mean_calc,
                err_calc=self.err_calc,
                primitive=self,
            )
            if isinstance(key, tuple):
                illum_idx = next(
                    (i for i, val in enumerate(key) if str(val).upper() != "BLOCKED"),
                    0,
                )
                output.generate_filename(suffix=f"coadded-fib{illum_idx + 1}")
            outputs.append(output)

        return dict(output=outputs)


def coadd_frames(
    input: list[str | DataModel],
    do_sigma_clip: bool = False,
    sigma_thresh_low: float | None = None,
    sigma_thresh_high: float | None = None,
    min_keep: int | float = 3,
    mean_calc: str = "wmean",
    err_calc: str = "wse",
    primitive: BasePrimitive | None = None,
):
    """
    Coadds a list of frames of the same kind into one model with the inverse-variance
    weighted mean of their data.

    The output error is the standard error of the weighted mean, and each output
    variance is the inverse of the sum of the inverses of that variance in the frames.
    The output DQ is the bitwise OR of
    the DQ of the frames used at each pixel, and the output mid-time is their mean.
    A single input frame is returned as it is.

    Parameters
    ----------
    input : list[str or DataModel]
        The files or data models to coadd.
    do_sigma_clip : bool, optional
        Whether to reject outlying frames at each pixel with sigma clipping first.
        Default is False.
    sigma_thresh_low : float or None, optional
        The low sigma clipping threshold in standard deviations. Default is None.
    sigma_thresh_high : float or None, optional
        The high sigma clipping threshold in standard deviations. Default is None.
    min_keep : int or float, optional
        The fewest frames sigma clipping keeps at each pixel; a value below 1 is a
        fraction of the number of frames. Default is 3.
    mean_calc : str, optional
        The method for the output data. Only ``'wmean'`` is implemented. Default is ``'wmean'``.
    err_calc : str, optional
        The method for the output errors. Only ``'wse'`` is implemented. Default is ``'wse'``.
    primitive : BasePrimitive or None, optional
        The primitive that is recorded in the output model's history. Default is None.

    Returns
    -------
    model_out : DataModel
        The coadded model, of the same class as the first input.
    """
    # A single input frame is already coadded; running the weighted coadd path
    # would NaN-out DQ-flagged pixels and break downstream trace finding.
    if len(input) == 1:
        only = input[0]
        return datamodels.open(only) if isinstance(only, str) else only

    # Open the models
    input_models = [datamodels.open(f) for f in input]

    # Get the attr names for data, err, etc.
    attrs = _get_data_attrs(input_models[0])

    # Create cubes
    input_frames = _make_frame_batch(input_models, attrs)

    # Coadd group
    result = _coadd_frames(
        input_frames,
        do_sigma_clip=do_sigma_clip,
        sigma_thresh_low=sigma_thresh_low,
        sigma_thresh_high=sigma_thresh_high,
        mean_calc=mean_calc,
        err_calc=err_calc,
        min_keep=min_keep,
    )

    # Output model class
    model_class_out = input_models[0].__class__
    model_out = model_class_out.from_datamodels(
        input_models,
        primitive=primitive,
    )

    for attr_common, attr_unique in attrs.items():
        setattr(model_out, attr_unique, result[attr_common])

    return model_out


def _get_data_attrs(input_model: datamodels.DataModel) -> dict[str, str]:
    attrs = {}

    # Main data attribute
    if input_model.has_extension("rate"):
        attrs["data"] = "rate"
    elif input_model.has_extension("bias"):
        attrs["data"] = "bias"
    elif input_model.has_extension("flat"):
        attrs["data"] = "flat"
    else:
        raise ValueError("Could not determine data attribute for input model.")

    # Error attribute
    err_ext = next((ext for ext in input_model.EXTENSIONS if "ERR" in ext), None)
    if err_ext is not None:
        attrs["err"] = err_ext

    # Variance attributes
    var_poisson_ext = next((ext for ext in input_model.EXTENSIONS if "VAR_POISSON" in ext), None)
    if var_poisson_ext is not None:
        attrs["var_poisson"] = var_poisson_ext
    var_rnoise_ext = next((ext for ext in input_model.EXTENSIONS if "VAR_RNOISE" in ext), None)
    if var_rnoise_ext is not None:
        attrs["var_rnoise"] = var_rnoise_ext

    # DQ attribute
    dq_ext = next((ext for ext in input_model.EXTENSIONS if "DQ" in ext), None)
    if dq_ext is not None:
        attrs["dq"] = dq_ext

    # Mid-time attribute
    mid_time_ext = next((ext for ext in input_model.EXTENSIONS if "MID_TIME" in ext), None)
    if mid_time_ext is not None:
        attrs["mid_time"] = mid_time_ext

    return attrs


def _make_frame_batch(
    input: list[str | DataModel],
    attrs: dict[str, str],
) -> dict[str, np.ndarray]:
    """
    Stacks each array of the input frames into a cube of shape ``(Nframes, Nrows, Ncols)``.

    Parameters
    ----------
    input : list[str or DataModel]
        The files or data models to stack.
    attrs : dict[str, str]
        The common names of the arrays (such as ``'data'`` and ``'err'``), mapped to their
        attribute names in the models, as `_get_data_attrs` returns them.

    Returns
    -------
    out : dict[str, np.ndarray]
        The cubes, keyed by the common names.
    """
    out = {}
    Nframes = len(input)
    for i in range(Nframes):
        model = datamodels.open(input[i])
        Nrows, Ncols = getattr(model, attrs["data"]).shape
        for attr_common, attr_unique in attrs.items():
            arr = getattr(model, attr_unique)
            if i == 0:
                out[attr_common] = np.zeros((Nframes, Nrows, Ncols), dtype=arr.dtype)
            out[attr_common][i, :, :] = arr
    return out


def _coadd_frames(
    input_frames: dict[str, np.ndarray],
    do_sigma_clip: bool = False,
    sigma_thresh_low: float | None = None,
    sigma_thresh_high: float | None = None,
    min_keep: int | float = 3,
    mean_calc: str = "wmean",
    err_calc: str = "wse",
) -> dict:
    """
    Coadd a cube of frames using a specified method.

    Parameters
    ----------
    input_frames : dict[str, np.ndarray]
        Dictionary containing the data cube and associated error, variance, DQ, and mid-time cubes.
    do_sigma_clip : bool, optional
        Whether to perform sigma clipping to reject outliers before coadding.
        Default is False.
    sigma_thresh_low : float | None, optional
        Lower threshold for sigma clipping. Default is None (no sigma clipping).
    sigma_thresh_high : float | None, optional
        Upper threshold for sigma clipping. Default is None (no sigma clipping).
    min_keep : int or float, optional
        Minimum number of good frames to keep after sigma clipping.
        If a float between 0 and 1, it is interpreted as a fraction of the total number of frames.
        If an integer greater than or equal to 1, it is interpreted as the absolute number of frames.
        Default is 3 (int).
    mean_calc : str, optional
        Method for calculating the mean. Currently only 'wmean' (weighted mean) is implemented.
        Default is 'wmean'.
    err_calc : str, optional
        Method for calculating the error. Currently only 'wse' (weighted standard error) is implemented.
        Default is 'wse'.
    """

    # Data
    data_cube = input_frames["data"]
    dq_cube = input_frames["dq"]
    err_cube = input_frames.get("err")  # Optional err input, but always output

    # Shape
    Nframes, Nrows, Ncols = data_cube.shape

    # Good values: finite data with no DQ flags
    mask = np.isfinite(data_cube) & (dq_cube == 0)

    # Noiseless frames are weighted equally, and the coadd gets zero errors below.
    noiseless = False
    if err_cube is not None:
        err_cube, noiseless = get_noiseless_errors(err_cube, 1.0, valid=mask)

    # Sigma clipping if requested
    if do_sigma_clip and Nframes > 3:
        if min_keep < 1:
            min_keep = int(np.ceil(min_keep * Nframes))
        min_keep = int(min_keep)
        sigma_clip_frames(
            data_cube,
            mask,
            sigma_thresh_low=sigma_thresh_low,
            sigma_thresh_high=sigma_thresh_high,
            min_keep=min_keep,
        )

    # The coadd uses only the values with dq == 0, so flag the non-finite and clipped ones
    dq_cube[~mask] |= DO_NOT_USE

    # Create output arrays
    data_out = np.full((Nrows, Ncols), np.nan, dtype=data_cube.dtype)
    err_out = np.full((Nrows, Ncols), np.nan, dtype=data_cube.dtype)
    dq_out = np.zeros((Nrows, Ncols), dtype=dq_cube.dtype)

    var_poisson_cube = input_frames.get("var_poisson")
    var_rnoise_cube = input_frames.get("var_rnoise")

    if var_poisson_cube is not None:
        var_poisson_out = np.full((Nrows, Ncols), np.nan, dtype=data_cube.dtype)
    else:
        var_poisson_out = None
    if var_rnoise_cube is not None:
        var_rnoise_out = np.full((Nrows, Ncols), np.nan, dtype=data_cube.dtype)
    else:
        var_rnoise_out = None

    mid_time_cube = input_frames.get("mid_time")

    if mid_time_cube is not None:
        mid_times_out = np.full((Nrows, Ncols), np.nan, dtype=mid_time_cube.dtype)
    else:
        mid_times_out = None

    _coadd_frames_numba(
        data_cube=data_cube,
        err_cube=err_cube,
        var_poisson_cube=var_poisson_cube,
        var_rnoise_cube=var_rnoise_cube,
        dq_cube=dq_cube,
        mid_time_cube=mid_time_cube,
        data_out=data_out,
        err_out=err_out,
        var_poisson_out=var_poisson_out,
        var_rnoise_out=var_rnoise_out,
        dq_out=dq_out,
        mid_times_out=mid_times_out,
    )

    if noiseless:
        err_out[np.isfinite(err_out)] = 0.0

    return dict(
        data=data_out,
        err=err_out,
        var_poisson=var_poisson_out,
        var_rnoise=var_rnoise_out,
        dq=dq_out,
        mid_time=mid_times_out,
    )


@njit(nogil=True, parallel=False, cache=True)
def _coadd_frames_numba(
    data_cube: np.ndarray,
    data_out: np.ndarray,
    dq_cube: np.ndarray,
    err_cube: np.ndarray | None = None,
    var_poisson_cube: np.ndarray | None = None,
    var_rnoise_cube: np.ndarray | None = None,
    mid_time_cube: np.ndarray | None = None,
    err_out: np.ndarray | None = None,
    var_poisson_out: np.ndarray | None = None,
    var_rnoise_out: np.ndarray | None = None,
    dq_out: np.ndarray | None = None,
    mid_times_out: np.ndarray | None = None,
):
    Nframes, Nrows, Ncols = data_cube.shape
    for i in prange(Nrows):
        for j in range(Ncols):
            # Good indices where dq == 0
            good = np.where(dq_cube[:, i, j] == 0)[0]
            n_good = len(good)

            # Case 1: No good pixels, nans
            if n_good == 0:
                data_out[i, j] = np.nan
                if err_out is not None:
                    err_out[i, j] = np.nan
                if var_poisson_out is not None:
                    var_poisson_out[i, j] = np.nan
                if var_rnoise_out is not None:
                    var_rnoise_out[i, j] = np.nan
                if dq_out is not None:
                    dq_out[i, j] = DO_NOT_USE
                if mid_times_out is not None:
                    mid_times_out[i, j] = np.nan
            # Case 2: One good pixel, just take that value
            elif n_good == 1:
                k = good[0]
                data_out[i, j] = data_cube[k, i, j]
                if err_out is not None:
                    err_out[i, j] = err_cube[k, i, j]
                if var_poisson_out is not None:
                    var_poisson_out[i, j] = var_poisson_cube[k, i, j]
                if var_rnoise_out is not None:
                    var_rnoise_out[i, j] = var_rnoise_cube[k, i, j]
                if dq_out is not None:
                    dq_out[i, j] = dq_cube[k, i, j]
                if mid_times_out is not None:
                    mid_times_out[i, j] = mid_time_cube[k, i, j]
            # Case 3: Multiple good pixels, weighted mean
            else:
                if err_cube is None:
                    w = np.ones(n_good, dtype=data_cube.dtype)
                else:
                    w = 1 / err_cube[good, i, j] ** 2
                w_sum = np.sum(w)
                data_out[i, j] = np.sum(w * data_cube[good, i, j]) / w_sum

                if err_out is not None:
                    err_out[i, j] = 1 / np.sqrt(w_sum)

                if var_poisson_out is not None:
                    var_poisson_out[i, j] = 1 / np.sum(1 / var_poisson_cube[good, i, j])
                if var_rnoise_out is not None:
                    var_rnoise_out[i, j] = 1 / np.sum(1 / var_rnoise_cube[good, i, j])
                if dq_out is not None:
                    dq_out[i, j] = bitwise_or_reduce_uint32(dq_cube[good, i, j])
                if mid_times_out is not None:
                    mid_times_out[i, j] = np.mean(mid_time_cube[good, i, j])


@njit(nogil=True, parallel=True, cache=True)
def sigma_clip_frames(
    data_cube: np.ndarray,
    mask_cube: np.ndarray,
    sigma_thresh_low: float | None = None,
    sigma_thresh_high: float | None = None,
    min_keep: int = 3,
):
    """
    Sigma clips the values of each pixel across the frames, and sets ``mask_cube`` to
    False in place for the values it rejects.
    """
    Nframes, Nrows, Ncols = data_cube.shape
    for i in prange(Nrows):
        for j in range(Ncols):
            sigma_clip(
                data_cube[:, i, j],
                mask_cube[:, i, j],
                sigma_thresh_low=sigma_thresh_low,
                sigma_thresh_high=sigma_thresh_high,
                min_keep=min_keep,
            )


@njit(nogil=True)
def sigma_clip(
    x: np.ndarray,
    mask: np.ndarray,
    sigma_thresh_low: float | None = None,
    sigma_thresh_high: float | None = None,
    maxiters: int = 50,
    min_keep: int = 3,
) -> tuple[np.ndarray, float, float, int]:
    """
    Perform sigma clipping on an input array.

    Parameters
    ----------
    x : np.ndarray
        Input array of data values to sigma clip.
    mask : np.ndarray
        Boolean array of the same shape as x where True indicates "good" and False indicates "bad".
    sigma_thresh_low : float | None, optional
        Low sigma threshold for sigma clipping. If None, no low sigma clipping is performed.
    sigma_thresh_high : float | None, optional
        High sigma threshold for sigma clipping. If None, no high sigma clipping is performed.
    maxiters : int, optional
        Maximum number of iterations for sigma clipping. Default is 50.
    min_keep : int, optional
        Minimum number of good values to keep after sigma clipping. Default is 3.

    Returns
    -------
    tuple[np.ndarray, float, float, int]
        Tuple of (mask_out, center, stddev, n_iters) where:
            - mask_out : boolean array of the same shape as input mask with outliers masked as False.
            - center : float, the biweight location of the input data.
            - stddev : float, the biweight midvariance (standard deviation) of the input data.
            - n_iters : int, number of iterations performed.
    """

    center = np.nan
    stddev = np.nan

    min_batch_size = 3

    for i in range(maxiters):
        x_masked = x[mask]  # select only unmasked values
        if len(x_masked) <= min_batch_size:
            break

        center = biweight_location(x_masked)
        var = biweight_midvariance(x_masked, M=center)
        stddev = np.sqrt(var)

        n_good = np.sum(mask)
        _mask_outliers(
            x,
            center,
            stddev,
            mask,
            sigma_thresh_low=sigma_thresh_low,
            sigma_thresh_high=sigma_thresh_high,
            min_keep=min_keep,
        )
        n_good_new = np.sum(mask)
        if n_good_new == n_good:
            break

    # Total number of iterations used
    iters_out = i + 1

    return mask, center, stddev, iters_out


@njit(nogil=True)
def _mask_outliers(
    x: np.ndarray,
    center: float,
    stddev: float,
    mask: np.ndarray,
    sigma_thresh_low: float | None = None,
    sigma_thresh_high: float | None = None,
    min_keep: int = 3,
) -> np.ndarray:
    """
    Mask outliers in a dataset based on sigma thresholds, respecting a
    minimum number of good values to retain.

    Parameters
    ----------
    x : np.ndarray
        1D array of data values.
    center : float
        Central location (e.g. mean or median) of the data.
    stddev : float
        Standard deviation of the data.
    mask : np.ndarray
        1D data mask where False is bad, True is good. Updated in-place.
    sigma_thresh_low : float | None, optional
        Low sigma threshold for outlier rejection. If None, no low-side
        clipping is performed.
    sigma_thresh_high : float | None, optional
        High sigma threshold for outlier rejection. If None, no high-side
        clipping is performed.
    min_keep : int, optional
        Minimum number of unmasked values to retain after clipping.
        Candidates are ranked from most to least extreme; the least extreme
        are preserved when the clip budget would otherwise be exceeded.
        Default is 3.

    Returns
    -------
    mask : np.ndarray
        Mask updated in-place and returned.
    """
    do_low = sigma_thresh_low is not None
    do_high = sigma_thresh_high is not None

    if do_low:
        low_thresh = -sigma_thresh_low * stddev
    if do_high:
        high_thresh = sigma_thresh_high * stddev

    # --- Pass 1: count good values and collect clipping candidates -------
    # Each candidate records its absolute residual and flat index so we can
    # rank by extremeness and honour min_keep.
    n_good = 0
    cand_resid = np.empty(x.size, dtype=np.float64)
    cand_idx = np.empty(x.size, dtype=np.int64)
    n_cand = 0

    flat = 0
    for flat, i in enumerate(np.ndindex(x.shape)):
        if mask[i]:
            n_good += 1
            res = x[i] - center
            if (do_low and res < low_thresh) or (do_high and res > high_thresh):
                cand_resid[n_cand] = abs(res)
                cand_idx[n_cand] = flat
                n_cand += 1

    if n_cand == 0:
        return mask

    # --- Determine how many we can actually clip -------------------------
    max_clip = n_good - min_keep
    if max_clip <= 0:
        return mask  # Already at or below min_keep; clip nothing.

    n_clip = min(n_cand, max_clip)

    # --- Pass 2: apply the mask ------------------------------------------
    if n_clip == n_cand:
        # Clip all candidates — no ranking needed.
        for k in range(n_cand):
            mask.flat[cand_idx[k]] = False
    else:
        # Keep the (n_cand - n_clip) least extreme candidates.
        # np.partition places the n_clip-th largest at index [n_cand - n_clip]
        # with everything to its right being >= that value.
        resids = cand_resid[:n_cand].copy()
        clip_threshold = np.partition(resids, n_cand - n_clip)[n_cand - n_clip]

        clipped = 0
        for k in range(n_cand):
            if clipped >= n_clip:
                break
            if cand_resid[k] >= clip_threshold:
                mask.flat[cand_idx[k]] = False
                clipped += 1

    return mask
