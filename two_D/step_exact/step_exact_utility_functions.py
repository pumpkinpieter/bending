#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 19:35:05 2021

@author: pv
"""
import numpy as np
import matplotlib.pyplot as plt
from ngsolve.special_functions import jv as ng_jv
from ngsolve.special_functions import hankel1 as ng_hankel1
from ngsolve.special_functions import hankel2 as ng_hankel2
from ngsolve.special_functions import kv as ng_kv

from ngsolve import x, y, log

r = (x ** 2 + y ** 2) ** .5
theta = log(x + 1j * y).imag

# Extend ngsolve functions to negative orders


def Jv(z, nu):
    if nu >= 0:
        return ng_jv(z, nu)
    else:
        sf = (nu/abs(nu)) ** int(abs(nu))
        return sf * ng_jv(z, int(abs(nu)))


def Kv(z, nu):
    if nu >= 0:
        return ng_kv(z, nu)
    else:
        sf = (nu/abs(nu)) ** int(abs(nu))
        return sf * ng_kv(z, int(abs(nu)))


def Hankel1(z, nu):
    if nu >= 0:
        return ng_hankel1(z, nu)
    else:
        sf = (nu/abs(nu)) ** int(abs(nu))
        return sf * ng_hankel1(z, int(abs(nu)))


def Hankel2(z, nu):
    if nu >= 0:
        return ng_hankel2(z, nu)
    else:
        sf = (nu/abs(nu)) ** int(abs(nu))
        return sf * ng_hankel2(z, int(abs(nu)))

# Derivative of jv and hankel1 (as ngsolve coefficient functions)


def Jvp(z, nu):
    return .5 * (Jv(z, nu - 1) - Jv(z, nu + 1))


def Jvpp(z, nu):
    return .25 * (Jv(z, nu - 2) - 2 * Jv(z, nu) + Jv(z, nu + 2))


def Hankel1p(z, nu):
    return .5 * (Hankel1(z, nu - 1) - Hankel1(z, nu + 1))


def Hankel1pp(z, nu):
    return .25 * (Hankel1(z, nu - 2) - 2 * Hankel1(z, nu) + Hankel1(z, nu + 2))


def Hankel2p(z, nu):
    return .5 * (Hankel2(z, nu - 1) - Hankel2(z, nu + 1))


def Hankel2pp(z, nu):
    return .25 * (Hankel2(z, nu - 2) - 2 * Hankel2(z, nu) + Hankel2(z, nu + 2))

# Plotting utility


def plotlogf(f, rmin, rmax, imin, imax, *args, title='',
             levels=25, truncate=False, h=2, equal=False,
             colorbar=True, rref=20, iref=20, figsize=(12, 8),
             log_off=False):
    """Create contour plot of complex function f on given range."""
    Xr = np.linspace(rmin, rmax, num=rref)
    Xi = np.linspace(imin, imax, num=iref)
    xr, xi = np.meshgrid(Xr, Xi)
    zs = xr + 1j * xi
    fx = f(zs, *args)

    if truncate:
        fx[np.abs(fx) > h] = 2  # ignore large values to focus on roots
    plt.figure(figsize=figsize)
    if equal:
        plt.axis('equal')
        plt.figure(figsize=(1.2 * (rmax - rmin), imax - imin))
    if log_off:
        plt.contour(xr, xi, np.abs(fx), levels=levels)
    else:
        plt.contour(xr, xi, np.log(np.abs(fx)), levels=levels)
    plt.grid(True)
    plt.title(title)
    plt.gca().set_facecolor('grey')
    if colorbar:
        plt.colorbar()


def plotlogf_real(f, x_min, x_max, *args, n=1000, figsize=(12, 8),
                  level=np.e, log_off=False, truncate=False, height=2):
    """Create contour plot of complex function f on given range."""

    xs = np.linspace(x_min, x_max, num=n)
    fx = f(xs, *args)

    plt.figure(figsize=figsize)

    if log_off:
        if truncate:
            fx[np.abs(fx) > height] = height  # truncate to height
        ys = np.abs(fx)
        plt.plot(xs, ys)
    else:
        ys = np.zeros_like(fx, dtype=float)
        ys[np.abs(fx) >= level] = np.log(np.abs(fx[np.abs(fx) >= level]))
        ys[np.abs(fx) < level] = np.abs(
            fx[np.abs(fx) < level]) * (np.log(level) / level)
        if truncate:
            ys[np.abs(ys) > height] = height
        plt.plot(xs, ys)
    bottom, top = plt.ylim()
    plt.ylim(0, top)
    plt.grid(True)
