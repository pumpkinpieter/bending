#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 15:04:42 2024

@author: pv

Utility functions for finding semi-analytic solutions to bent slab waveguide.
"""
import numpy as np
import matplotlib.pyplot as plt

from wolframclient.evaluation import WolframLanguageSession
from wolframclient.language import wl

session = WolframLanguageSession()
session.start()


def isiterable(x):
    """Return iterability of x."""
    try:
        iter(x)
        return True
    except TypeError:
        return False


def wrap_wolfram_func(nu, z, wl_Func):
    """Return vector function version of given wolfram function wl_Func.

    Assumes working in an instance of WolframLanguageSession named session.
    Hence you must include the following:

        from wolframclient.evaluation import WolframLanguageSession
        from wolframclient.language import wl
        session = WolframLanguageSession()

    in your code prior to using this function. Alternately, you could
    import the variable 'session' already defined in this module.

    """
    nu_itr, z_itr = isiterable(nu), isiterable(z)

    if z_itr and nu_itr:
        raise TypeError("Wolfram won't evaluate if both nu and z are iterable.")

    if isinstance(z, int) and isinstance(nu, int):
        z, nu = complex(z), complex(nu)

    # Notes on Process below:
    # To allow passing lists or arrays,
    # we convert the iterable inputs to complex arrays prior to evaluation.
    # Wolfram requires lists as inputs rather than arrays,
    # so parameter arrays are passed using .tolist() method
    # Evaluation returns a (possibly nested) tuple. These
    # tuples might be ragged if one of the inputs evaluates
    # to a purely real number, so wl.ReIm is called to ensure a tuple of
    # two outputs for each input.  Finally the complex output array
    # is constructed from the result.

    if z_itr:
        z = np.array(z, dtype=np.complex128)
        result = session.evaluate(wl.ReIm(wl_Func(nu, z.tolist())))
        result = np.array(result)
        return result[..., 0] + 1j * result[..., 1]

    elif nu_itr:
        nu = np.array(nu, dtype=np.complex128)
        result = session.evaluate(wl.ReIm(wl_Func(nu.tolist(), z)))
        result = np.array(result)
        return result[..., 0] + 1j * result[..., 1]

    else:
        z, nu = complex(z), complex(nu)
        result = session.evaluate(wl.ReIm(wl_Func(nu, z)))
        result = np.array(result)
        return result[0] + 1j * result[1]


def BesselJ(nu, z):
    """Wrap BesselJ."""
    return wrap_wolfram_func(nu, z, wl.BesselJ)


def BesselY(nu, z):
    """Wrap BesselY."""
    return wrap_wolfram_func(nu, z, wl.BesselY)


def Hankel1(nu, z):
    """Wrap Hankel1."""
    return wrap_wolfram_func(nu, z, wl.HankelH1)


def Hankel2(nu, z):
    """Wrap Hankel2."""
    return wrap_wolfram_func(nu, z, wl.HankelH2)


def Bessel_determinant_custom(nu, a, b, n1, n2, wavelength, model,
                              verbose=False):
    """Calculate determinant for Bessel function matching with complex
        orders using custom model with provided functions."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    Inner, Outer = model['Inner'], model['Outer']
    Core1, Core2 = model['Core1'], model['Core2']
    if verbose:
        print('Evaluating inner model at left interface.\n')

    Ia2 = Inner(nu, a2)
    Ipa2 = (nu / a2) * Ia2 - Inner(nu + 1, a2)
    if verbose:
        print('Evaluating core model at left interface.\n')

    C1a1, C2a1 = Core1(nu, a1), Core2(nu, a1)
    C1pa1 = (nu / a1) * C1a1 - Core1(nu + 1, a1)
    C2pa1 = (nu / a1) * C2a1 - Core2(nu + 1, a1)
    if verbose:
        print('Evaluating core model at right interface.\n')

    C1b1, C2b1 = Core1(nu, b1), Core2(nu, b1)
    C1pb1 = (nu / b1) * C1b1 - Core1(nu + 1, b1)
    C2pb1 = (nu / b1) * C2b1 - Core2(nu + 1, b1)
    if verbose:
        print('Evaluating outer model at right interface.\n')

    Ob2 = Outer(nu, b2)
    Opb2 = (nu / b2) * Ob2 - Outer(nu + 1, b2)

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    B = n1 * Ia2 * C2pa1 - n2 * C2a1 * Ipa2
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1
    D = n1 * Ia2 * C1pa1 - n2 * C1a1 * Ipa2

    return A * B - C * D


def Bessel_coefficients_custom(nu, a, b, n1, n2, wavelength, model):
    """Return exact matching coefficients for custom model."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    Inner, Outer = model['Inner'], model['Outer']
    Core1, Core2 = model['Core1'], model['Core2']

    Ia2 = Inner(nu, a2)
    C1a1, C2a1 = Core1(nu, a1), Core2(nu, a1)

    C1b1, C2b1 = Core1(nu, b1), Core2(nu, b1)
    C1pb1 = (nu / b1) * C1b1 - Core1(nu + 1, b1)
    C2pb1 = (nu / b1) * C2b1 - Core2(nu + 1, b1)

    Ob2 = Outer(nu, b2)
    Opb2 = (nu / b2) * Ob2 - Outer(nu + 1, b2)

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1

    A1 = C
    B1 = -A
    A0 = 1/Ia2 * (A1 * C1a1 + B1 * C2a1)
    B0 = 1/Ob2 * (A1 * C1b1 + B1 * C2b1)

    return A0, B0, A1, B1


def Bessel_matrix(nu, a, b, n1, n2, wavelength, model):
    """Return bessel matching matrix."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    Inner, Outer = model['Inner'], model['Outer']
    Core1, Core2 = model['Core1'], model['Core2']

    Ia2 = Inner(nu, a2)
    Ipa2 = (nu / a2) * Ia2 - Inner(nu + 1, a2)

    C1a1, C2a1 = Core1(nu, a1), Core2(nu, a1)
    C1pa1 = (nu / a1) * C1a1 - Core1(nu + 1, a1)
    C2pa1 = (nu / a1) * C2a1 - Core2(nu + 1, a1)

    C1b1, C2b1 = Core1(nu, b1), Core2(nu, b1)
    C1pb1 = (nu / b1) * C1b1 - Core1(nu + 1, b1)
    C2pb1 = (nu / b1) * C2b1 - Core2(nu + 1, b1)

    Ob2 = Outer(nu, b2)
    Opb2 = (nu / b2) * Ob2 - Outer(nu + 1, b2)

    M = np.zeros((4, 4), dtype=np.complex128)

    M[0, :] = Ia2,  0,  -C1a1, -C2a1
    M[1, :] = 0,  Ob2,  -C1b1, -C2b1
    M[2, :] = n2 * Ipa2, 0, -n1 * C1pa1, -n1 * C2pa1
    M[3, :] = 0, n2 * Opb2, -n1 * C1pb1, -n1 * C2pb1

    return M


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
