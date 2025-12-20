#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jul 24 17:19:28 2021.

@author: pv
"""
import numpy as np
# import matplotlib.pyplot as plt
# import scipy.special as ss


def zp(z):
    """Zeta function for 0 < z <= 1."""
    return 3/2 * (np.log((1 + np.sqrt(1 - z**2)) / z) -
                  np.sqrt(1 - z**2)) ** (2/3)


def zm(z):
    """Zeta function for 1 <= z < infty."""
    return -3/2 * (np.sqrt(z**2 - 1) - np.arccos(1 / z)) ** (2/3)


def zeta(z):
    """Solution to y * (dy/dz)^2 = (1-z^2) / z^2 for positive real z."""
    z = np.array(z)  # Create array with inferred data type
    if np.any(type(z) == complex) \
            or np.any(type(z) == np.complex128):
        raise NotImplementedError("Complex arguments not implemented.")
    if np.any(z < 1e-18):
        raise ValueError("Zeta not defined for negative real z.")
    out = np.zeros_like(z)
    p, m, o = np.where(z < 1), np.where(z > 1), np.where(z == 1)
    out[p] = zp(z[p])
    out[m] = zm(z[m])
    out[o] = 0
    return out
