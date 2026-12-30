"""Plots of the RVs recovered from simulated spectra of a star at a set of injected RVs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_rv_residuals(
    vel_star: np.ndarray,
    rv: np.ndarray,
    rv_err: np.ndarray,
    title: str,
    path: str | Path,
) -> None:
    """
    Plots RV_recovered - RV_injected against RV_injected, and saves it as a PNG.

    The residuals have the sign of the line bias of :func:`plot_line_bias`. They are markers with
    the RV errors as error bars, and the y range is centered on their mean, which is a dashed line.
    The title's second line gives the mean of the residuals in m/s and their standard deviation in
    cm/s.

    Parameters
    ----------
    vel_star : np.ndarray
        The injected RVs, in m/s.
    rv : np.ndarray
        The recovered RVs, in m/s.
    rv_err : np.ndarray
        The errors of the recovered RVs, in m/s.
    title : str
        The first line of the figure's title.
    path : str or Path
        The PNG file the figure is saved to.
    """
    residual = rv - vel_star
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(vel_star / 1e3, residual, yerr=rv_err, fmt="o", markersize=3, elinewidth=0.8)
    mean = np.mean(residual)
    ax.axhline(mean, color="gray", lw=0.8, ls="--")
    # The limits follow the spread of the points and their error bars.
    half_range = 1.5 * max(np.max(np.abs(residual - mean) + rv_err), 0.005)
    ax.set_ylim(mean - half_range, mean + half_range)
    ax.set_title(
        f"{title}\n"
        rf"mean($\mathrm{{RV_{{rec}}}} - \mathrm{{RV_{{inj}}}}$) = {mean:.5f} m/s, "
        rf"std($\mathrm{{RV_{{rec}}}} - \mathrm{{RV_{{inj}}}}$) = {np.std(residual) * 100:.3f} cm/s",
        fontsize=11,
    )
    ax.set_xlabel("RV_injected (km/s)")
    ax.set_ylabel(r"$\mathrm{RV_{rec}} - \mathrm{RV_{inj}}$ (m/s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def get_match(order: int, rest_wave: float, chunk_mode: str) -> int | tuple[int, float]:
    """
    Returns the key that matches a line across the injected RVs.

    In ``chunk_mode`` "order" a chunk is a whole order with a WAVECENTER fixed in the observed
    frame, so the key is its order. Otherwise the key is its order and its rest wavelength in
    microns, rounded to 7 decimals.
    """
    if chunk_mode == "order":
        return int(order)
    return (int(order), round(float(rest_wave), 7))


def calc_line_bias(
    vel_star: np.ndarray,
    lines: list,
    chunk_mode: str,
) -> tuple[list, list, np.ndarray]:
    """
    Returns the match key of each line, its order and mean rest wavelength for labels, and its bias at each injected RV.

    ``lines`` holds, for each injected RV, the order, rest wavelength (microns) and recovered RV
    (m/s) of each line, as three arrays. Lines are matched across the injected RVs by
    :func:`get_match`. The bias is RV_recovered - RV_injected in m/s, NaN where the line wasn't
    measured, of shape (Nlines, Nrvs).
    """
    bias = {}
    waves = {}
    for i, (orders, rest_waves, rvs) in enumerate(lines):
        for order, rest_wave, rv in zip(orders, rest_waves, rvs):
            match = get_match(order, rest_wave, chunk_mode)
            bias.setdefault(match, np.full(len(vel_star), np.nan))[i] = rv - vel_star[i]
            waves.setdefault(match, []).append(rest_wave)
    matches = list(bias)
    keys = [(m if chunk_mode == "order" else m[0], np.mean(waves[m])) for m in matches]
    table = np.array(list(bias.values()))
    return matches, keys, table


def plot_line_bias(
    vel_star: np.ndarray,
    lines: list,
    chunk_mode: str,
    title: str,
    path: str | Path,
) -> None:
    """
    Plots the bias of each line against the injected RV, prints the lines with the largest mean bias and the largest change of bias, and saves the plot as a PNG.

    ``lines`` holds, for each injected RV, the order, rest wavelength (microns) and recovered RV
    (m/s) of each line, as three arrays. A line is one mask line in one order, matched across the
    injected RVs by :func:`get_match`. Its bias at an injected RV is RV_recovered - RV_injected of
    that line. The plot shows each line's bias minus its mean over the injected RVs, in gray, and
    the ten lines whose bias scatters most (largest standard deviation over the injected RVs) in
    color, with that standard deviation in the legend. In ``chunk_mode`` "order" the legend names
    each line by its order, and otherwise by its mean rest wavelength and order.

    Parameters
    ----------
    vel_star : np.ndarray
        The injected RVs, in m/s.
    lines : list
        The order, rest wavelength and RV of each line at each injected RV.
    chunk_mode : str
        The ``chunk_mode`` of the CCF, "order" or "lbl".
    title : str
        The first line of the figure's title.
    path : str or Path
        The PNG file the figure is saved to.
    """
    _, keys, table = calc_line_bias(vel_star, lines, chunk_mode)
    mean_bias = np.nanmean(table, axis=1)
    change = np.nanmax(table, axis=1) - np.nanmin(table, axis=1)
    std = np.nanstd(table, axis=1)
    Nrvs = np.sum(np.isfinite(table), axis=1)

    print(
        f"{title}: {len(keys)} lines, {np.sum(Nrvs == len(vel_star))} measured at every injected RV",
    )
    print("  largest |mean bias|:")
    for j in np.argsort(-np.abs(mean_bias))[:5]:
        print(
            f"    {keys[j][1]:.5f} um, order {keys[j][0]}: mean bias {mean_bias[j]:+8.1f} m/s, "
            f"change {change[j]:7.1f} m/s, measured at {Nrvs[j]} of {len(vel_star)} RVs",
        )
    print("  largest change of bias over the injected RVs (max - min):")
    for j in np.argsort(-change)[:5]:
        print(
            f"    {keys[j][1]:.5f} um, order {keys[j][0]}: change {change[j]:7.1f} m/s, "
            f"mean bias {mean_bias[j]:+8.1f} m/s, measured at {Nrvs[j]} of {len(vel_star)} RVs",
        )

    fig, ax = plt.subplots(figsize=(11, 6))
    for row, m in zip(table, mean_bias):
        ax.plot(vel_star / 1e3, row - m, color="0.7", lw=0.6)
    for j in np.argsort(-std)[:10]:
        if chunk_mode == "order":
            name = f"order {keys[j][0]}"
        else:
            name = f"{keys[j][1]:.5f} um, order {keys[j][0]}"
        ax.plot(
            vel_star / 1e3,
            table[j] - mean_bias[j],
            "o-",
            ms=3,
            lw=1.2,
            label=f"{name} (mean bias {mean_bias[j]:+.0f} m/s, std {std[j]:.2f} m/s)",
        )
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_title(
        f"{title}\nbias of each line minus its mean over the injected RVs; "
        f"median change (max - min) {np.median(change):.2f} m/s",
        fontsize=10,
    )
    ax.set_xlabel("RV_injected (km/s)")
    ax.set_ylabel("line bias - mean line bias (m/s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
