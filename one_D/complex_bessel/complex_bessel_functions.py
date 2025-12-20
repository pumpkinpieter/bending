#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 15 20:48:23 2021.

Implementation of Bessel functions with complex orders.

@author: pv

Notes
-----
    1) The small argument implementations are hampered by how we compute Y.
        Need to implement a more stable version.  Look to scipy and amos for
        guidance.

    2) In particular, this issue arises from dividing by sin(nu * pi).  For
        complex nu with non-zero imaginary part, stability goes out to same
        level as J.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gamma


def Bessel_small_inputs(nu, z, tol=1e-20, maxiter=10000):
    """Compute Bessel functions of both kinds with complex order nu and
    complex input z.

    Based on Froebenius method solution of Bessel equation, which yields
    series solution. Here we calculate series up to term k.  This is
    numerically unstable for all but moderately sized values of z and nu.

    Inputs
    ------
    nu: complex
        Order of desired Bessel functions.

    z: complex
        Argument of Bessel functions.

    tol: optional float
        Tolerance for stopping algorithm.

    maxiter: optional int
        Maximum iterations for algorithm.

    Returns
    -------
    J, Y, H1, H2: complex
        Bessel and Hankel functions of first and second kinds of order nu
        evaluated at z.
    """
    # Check if real part of order is integer, if so replace with nearby point.
    nu = np.array(nu, dtype=np.complex128)
    msk = np.logical_and(np.abs(nu.real.astype(int) - nu.real)
                         < 1e-13, np.abs(nu.imag) < 1e-13)
    nu = np.where(msk, nu.real + 1e-9 + nu.imag * 1j, nu)

    z = np.array(z)
    if np.any(np.abs(z) > 15):
        raise ValueError("Input magnitude must be less than 15.  Use\
 Bessel_large_inputs.")

    if np.min(z) < 1e-14:
        raise ValueError("Can't put in non-positive z values.")

    J_plus = 0
    J_minus = 0

    J_prime_plus = 0
    J_prime_minus = 0

    old_term_plus = 0
    new_term_plus = 1 / gamma(nu + 1) * (z/2) ** nu

    old_term_minus = 0
    new_term_minus = 1 / gamma(-nu + 1) * (z/2) ** (-nu)

    J_plus += new_term_plus
    J_minus += new_term_minus

    old_der_plus = 0
    old_der_minus = 0

    new_der_plus = new_term_plus * nu / z
    new_der_minus = new_term_minus * -nu / z

    J_prime_plus += new_der_plus
    J_prime_minus += new_der_minus

    d_p = np.abs(new_term_plus - old_term_plus)
    d_m = np.abs(new_term_minus - old_term_minus)
    D_p = np.abs(new_der_plus - old_der_plus)
    D_m = np.abs(new_der_minus - old_der_minus)
    d = max(np.max(d_m), np.max(d_p), np.max(D_m), np.max(D_p))

    old_term_plus = new_term_plus
    old_term_minus = new_term_minus
    old_der_plus = new_der_plus
    old_der_minus = new_der_minus

    m = 1
    while np.sum(d) > tol:

        if m > maxiter:
            print("Maximum iterations exceeded without convergence.")
            break

        new_term_plus = old_term_plus * (-1 / (m * (nu + m)) * (z / 2))
        new_term_minus = old_term_minus * (-1 / (m * (-nu + m)) * (z / 2))

        new_der_plus = new_term_plus * (nu / 2 + m)
        new_der_minus = new_term_minus * (-nu / 2 + m)

        new_term_plus = new_term_plus * (z / 2)
        new_term_minus = new_term_minus * (z / 2)

        d_p = np.abs(new_term_plus - old_term_plus)
        d_m = np.abs(new_term_minus - old_term_minus)
        D_p = np.abs(new_der_plus - old_der_plus)
        D_m = np.abs(new_der_minus - old_der_minus)
        d = max(np.max(d_m), np.max(d_p), np.max(D_m), np.max(D_p))

        J_plus += new_term_plus
        J_minus += new_term_minus

        J_prime_plus += new_der_plus
        J_prime_minus += new_der_minus

        old_term_plus = new_term_plus
        old_term_minus = new_term_minus

        old_der_plus = new_der_plus
        old_der_minus = new_der_minus

        m += 1

    J = J_plus
    Jp = J_prime_plus

    Y = (J_plus * np.cos(nu * np.pi) - J_minus) / np.sin(nu * np.pi)
    Yp = (J_prime_plus * np.cos(nu * np.pi) -
          J_prime_minus) / np.sin(nu * np.pi)

    H1 = J + 1j * Y
    H2 = J - 1j * Y

    H1p = Jp + 1j * Yp
    H2p = Jp - 1j * Yp

    C = {'J': J, 'Jp': Jp, 'Y': Y, 'Yp': Yp,
         'H1': H1, 'H2': H2, 'H1p': H1p, 'H2p': H2p}

    return C


def Bessel_large_inputs(nu, z, tol=1e-20, maxiter=10000):
    """Compute Bessel function of first kind with complex order nu and complex
    input z.

    Based on Asymptotic expansion in section 10.17(i) of the DLMF (Digital
    Library of Mathematical Functions).  To be used for large, positive real
    z. Not likely to hold for large order.

    Returns
    -------
    J, Jp, Y, Yp, H1, H1p, H2, H2p: in that order.
    """
    C = 4 * nu ** 2
    sum_even_func = 1
    sum_odd_func = 0

    sum_even_der = 1
    sum_odd_der = 0

    end = C + 3

    old_term = 1
    k = 1

    new_term = old_term * (-1 * (C - (2 * k - 1) ** 2)) / (z * k * 8)
    der_term = old_term * -1 * end / (z * k * 8)

    d = np.abs(new_term)
    dd = np.abs(der_term)

    sum_odd_func += new_term
    sum_odd_der += der_term

    old_term = new_term
    k += 1

    while np.sum(d) > tol or np.sum(dd) > tol:

        if k > maxiter:
            print("Maximum iterations exceeded without convergence.")
            break

        new_term = old_term * (-1 * (C - (2 * k - 1) ** 2)) / (z * k * 8)
        end = end + 4 * (2 * k - 1)
        new_der_term = old_term * -1 * end / (z * k * 8)

        d = np.abs(new_term - old_term)
        dd = np.abs(new_der_term - der_term)

        if k % 2 == 0:
            sum_even_func += new_term
            sum_even_der += new_der_term
        else:
            sum_odd_func += new_term
            sum_odd_der += new_der_term

        old_term = new_term
        der_term = new_der_term

        k += 1

    w = z - .5 * nu * np.pi - .25 * np.pi
    A = np.sqrt(2 / (np.pi * z))

    cos_w, sin_w = np.cos(w), np.sin(w)

    J = A * (cos_w * sum_even_func + sin_w * sum_odd_func)
    Y = A * (sin_w * sum_even_func - cos_w * sum_odd_func)

    Jp = - A * (sin_w * sum_even_der - cos_w * sum_odd_der)
    Yp = A * (cos_w * sum_even_der + sin_w * sum_odd_der)

    H1 = J + 1j * Y
    H2 = J - 1j * Y

    H1p = Jp + 1j * Yp
    H2p = Jp - 1j * Yp

    C = {'J': J, 'Y': Y, 'Jp': Jp, 'Yp': Yp,
         'H1': H1, 'H1p': H1p, 'H2': H2, 'H2p': H2p}

    return C


def Bessel_determinant(nu, a, b, n1, n2, wavelength,
                       model={'Inner': 'J', 'Core1': 'H1',
                              'Core2': 'H2', 'Outer': 'H2'}):
    """Calculate determinant for Bessel function matching with complex
    orders using given model and our implementation of Bessel functions."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    r_max = max([a1, b1, a2, b2])
    r_min = min([a1, b1, a2, b2])

    if r_max < 15:
        Da1 = Bessel_small_inputs(nu, a1)
        Da2 = Bessel_small_inputs(nu, a2)
        Db1 = Bessel_small_inputs(nu, b1)
        Db2 = Bessel_small_inputs(nu, b2)

    elif r_min > 20:
        Da1 = Bessel_large_inputs(nu, a1)
        Da2 = Bessel_large_inputs(nu, a2)
        Db1 = Bessel_large_inputs(nu, b1)
        Db2 = Bessel_large_inputs(nu, b2)
    else:
        raise NotImplementedError("Intermediate arguments not implemented.")

    Ia2, Ipa2 = Da2[model['Inner']], Da2[model['Inner'] + 'p']

    C1a1, C2a1 = Da1[model['Core1']], Da1[model['Core2']]
    C1pa1, C2pa1 = Da1[model['Core1'] + 'p'], Da1[model['Core2'] + 'p']

    C1b1, C2b1 = Db1[model['Core1']], Db1[model['Core2']]
    C1pb1, C2pb1 = Db1[model['Core1'] + 'p'], Db1[model['Core2'] + 'p']

    Ob2, Opb2 = Db2[model['Outer']], Db2[model['Outer'] + 'p']

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    B = n1 * Ia2 * C2pa1 - n2 * C2a1 * Ipa2
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1
    D = n1 * Ia2 * C1pa1 - n2 * C1a1 * Ipa2

    return A * B - C * D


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
        print('Evaluating inner model at inner interface.\n')

    Ia2 = Inner(nu, a2)
    Ipa2 = (nu / a2) * Ia2 - Inner(nu + 1, a2)
    if verbose:
        print('Evaluating core model at inner interface.\n')

    C1a1, C2a1 = Core1(nu, a1), Core2(nu, a1)
    C1pa1 = (nu / a1) * C1a1 - Core1(nu + 1, a1)
    C2pa1 = (nu / a1) * C2a1 - Core2(nu + 1, a1)
    if verbose:
        print('Evaluating core model at outer interface.\n')

    C1b1, C2b1 = Core1(nu, b1), Core2(nu, b1)
    C1pb1 = (nu / b1) * C1b1 - Core1(nu + 1, b1)
    C2pb1 = (nu / b1) * C2b1 - Core2(nu + 1, b1)
    if verbose:
        print('Evaluating outer model at outer interface.\n')

    Ob2 = Outer(nu, b2)
    Opb2 = (nu / b2) * Ob2 - Outer(nu + 1, b2)

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    B = n1 * Ia2 * C2pa1 - n2 * C2a1 * Ipa2
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1
    D = n1 * Ia2 * C1pa1 - n2 * C1a1 * Ipa2

    return A * B - C * D


def Bessel_coefficients(nu, a, b, n1, n2, wavelength,
                        model={'Inner': 'J', 'Core1': 'H1',
                               'Core2': 'H2', 'Outer': 'H2'}):
    """Return exact matching coefficients."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    r_max = max([a1, b1, a2, b2])

    if r_max < 15:
        Da1, Da2 = Bessel_small_inputs(nu, a1), Bessel_small_inputs(nu, a2)
        Db1, Db2 = Bessel_small_inputs(nu, b1), Bessel_small_inputs(nu, b2)

    else:
        Da1, Da2 = Bessel_large_inputs(nu, a1), Bessel_large_inputs(nu, a2)
        Db1, Db2 = Bessel_large_inputs(nu, b1), Bessel_large_inputs(nu, b2)

    Ia2 = Da2[model['Inner']]

    C1a1, C2a1 = Da1[model['Core1']], Da1[model['Core2']]

    C1b1, C2b1 = Db1[model['Core1']], Db1[model['Core2']]
    C1pb1, C2pb1 = Db1[model['Core1'] + 'p'], Db1[model['Core2'] + 'p']

    Ob2, Opb2 = Db2[model['Outer']], Db2[model['Outer'] + 'p']

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1

    A1 = C
    B1 = -A
    A0 = 1/Ia2 * (A1 * C1a1 + B1 * C2a1)
    B0 = 1/Ob2 * (A1 * C1b1 + B1 * C2b1)

    return A0, B0, A1, B1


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
