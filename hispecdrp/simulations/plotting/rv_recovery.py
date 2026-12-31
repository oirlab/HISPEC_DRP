"""Plots for injected-RV recovery tests."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def get_match(order, rest_wave, chunk_mode: str):
    """Return the key that identifies one CCF chunk across injected RVs."""
    mode = str(chunk_mode).lower()
    if mode == "lbl":
        return (int(order), round(float(rest_wave), 6))
    return int(order)


def calc_line_bias(vel_star, lines, chunk_mode: str):
    """
    Match CCF chunks across injected RVs and return their RV bias.

    ``lines`` is a list, one entry per injected RV, of ``(orders, rest_waves, rvs)``.
    Returns ``(matches, keys, table)`` where ``table[j, i]`` is
    ``RV_recovered - RV_injected`` of chunk ``j`` at injected RV ``i``.
    """
    vel_star = np.asarray(vel_star, dtype=float)
    keys = []
    seen = set()
    for orders, rest_waves, _rvs in lines:
        for order, rest_wave in zip(orders, rest_waves):
            key = get_match(order, rest_wave, chunk_mode)
            if key not in seen:
                seen.add(key)
                keys.append(key)
    matches = list(keys)
    table = np.full((len(keys), len(vel_star)), np.nan)
    index = {key: j for j, key in enumerate(keys)}
    for i, (orders, rest_waves, rvs) in enumerate(lines):
        for order, rest_wave, rv in zip(orders, rest_waves, rvs):
            key = get_match(order, rest_wave, chunk_mode)
            table[index[key], i] = float(rv) - float(vel_star[i])
    return matches, keys, table


def plot_rv_residuals(vel_star, rv, rv_err, title: str, path) -> None:
    """Plot recovered minus injected RV against the injected RV and save a PNG."""
    vel_star = np.asarray(vel_star, dtype=float)
    rv = np.asarray(rv, dtype=float)
    rv_err = np.asarray(rv_err, dtype=float)
    residual = rv - vel_star
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.errorbar(vel_star / 1e3, residual, yerr=rv_err, fmt="o", ms=4, lw=1)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("RV_injected (km/s)")
    ax.set_ylabel("RV_recovered - RV_injected (m/s)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def plot_line_bias(vel_star, lines, chunk_mode: str, title: str, path) -> None:
    """Plot each chunk's RV bias against the injected RV and save a PNG."""
    vel_star = np.asarray(vel_star, dtype=float)
    _matches, keys, table = calc_line_bias(vel_star, lines, chunk_mode)
    std = np.nanstd(table, axis=1)
    top = set(np.argsort(-std)[:10])
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for j, key in enumerate(keys):
        color = f"C{j % 10}" if j in top else "0.75"
        lw = 1.4 if j in top else 0.6
        label = None
        if j in top:
            if isinstance(key, tuple):
                label = f"order {key[0]}, {key[1]:.5f} um"
            else:
                label = f"order {key}"
        ax.plot(vel_star / 1e3, table[j], color=color, lw=lw, label=label)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("RV_injected (km/s)")
    ax.set_ylabel("RV_recovered - RV_injected (m/s)")
    ax.set_title(f"{title}\nchunk bias; the ten most scattered chunks are colored")
    if top:
        ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)
