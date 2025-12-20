#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jul 24 21:33:30 2021.

@author: pv
"""
import numpy as np
from .complex_bessel import Bessel_large_inputs, Bessel_small_inputs


def Bessel_matrix_large_inputs(nu, a, b, n1, n2, wavelength,
                               model={'Inner': 'J', 'Core1': 'H1',
                                      'Core2': 'H2', 'Outer': 'H2'}):
    """Return Bessel function matching matrix of order nu."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a

    b1 = n1 * k0 * b
    b2 = n2 * k0 * b

    M = np.zeros((4, 4), dtype=np.complex128)

    Da1, Da2 = Bessel_large_inputs(nu, a1), Bessel_large_inputs(nu, a2)
    Db1, Db2 = Bessel_large_inputs(nu, b1), Bessel_large_inputs(nu, b2)

    Ia2, Ipa2 = Da2[model['Inner']], Da2[model['Inner'] + 'p']

    C1a1, C2a1 = Da1[model['Core1']], Da1[model['Core2']]
    C1pa1, C2pa1 = Da1[model['Core1'] + 'p'], Da1[model['Core2'] + 'p']

    C1b1, C2b1 = Db1[model['Core1']], Db1[model['Core2']]
    C1pb1, C2pb1 = Db1[model['Core1'] + 'p'], Db1[model['Core2'] + 'p']

    Ob2, Opb2 = Db2[model['Outer']], Db2[model['Outer'] + 'p']

    M[0, :] = Ia2,  0,  -C1a1, -C2a1
    M[1, :] = 0,  Ob2,  -C1b1, -C2b1
    M[2, :] = n2 * Ipa2,   0, -n1 * C1pa1, -n1 * C2pa1
    M[3, :] = 0,   n2 * Opb2, -n1 * C1pb1, -n1 * C2pb1

    return M


def Bessel_determinant_custom(nu, a, b, n1, n2, wavelength, model):
    """Calculate determinant for Bessel function matching with complex\
        orders using custom model with provided functions."""
    k0 = 2 * np.pi / wavelength

    a1 = n1 * k0 * a
    a2 = n2 * k0 * a
    b1 = n1 * k0 * b
    b2 = n2 * k0 * b
    print('done setting points.\n')
    Inner, Inner_p = model['Inner'], model['Inner_p']
    Core1, Core1_p = model['Core1'], model['Core1_p']
    Core2, Core2_p = model['Core2'], model['Core2_p']
    Outer, Outer_p = model['Outer'], model['Outer_p']
    print('evaluating inner model.\n')
    Ia2, Ipa2 = Inner(nu, a2), Inner_p(nu, a2)
    print('done evaluating inner model.\n')
    C1a1, C2a1 = Core1(nu, a1), Core2(nu, a1)
    C1pa1, C2pa1 = Core1_p(nu, a1), Core2_p(nu, a1)
    print('done evaluating first function in core region.\n')
    C1b1, C2b1 = Core1(nu, b1), Core2(nu, b1)
    C1pb1, C2pb1 = Core1_p(nu, b1), Core2_p(nu, b1)
    print('done evaluating second function in core region.\n')

    Ob2, Opb2 = Outer(nu, b2), Outer_p(nu, b2)
    print('done evaluating function in outer region.\n')

    A = n2 * C1b1 * Opb2 - n1 * Ob2 * C1pb1
    B = n1 * Ia2 * C2pa1 - n2 * C2a1 * Ipa2
    C = n2 * C2b1 * Opb2 - n1 * Ob2 * C2pb1
    D = n1 * Ia2 * C1pa1 - n2 * C1a1 * Ipa2

    return A * B - C * D


def det_large_inputs(nu, a1, a2, b1, b2, n1, n2,
                     model={'Inner': 'J', 'Core1': 'H1',
                            'Core2': 'H2', 'Outer': 'H2'}):
    """Calculate determinant for Bessel function matching with complex\
    orders and large arguments, according to model."""
    Da1 = Bessel_large_inputs(nu, a1)
    Da2 = Bessel_large_inputs(nu, a2)
    Db1 = Bessel_large_inputs(nu, b1)
    Db2 = Bessel_large_inputs(nu, b2)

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


def det_small_inputs(nu, a1, a2, b1, b2, n1, n2,
                     model={'Inner': 'J', 'Core1': 'H1',
                            'Core2': 'H2', 'Outer': 'H2'}):
    """Calculate determinant for Bessel function matching with complex\
    orders and small arguments."""
    Da1 = Bessel_small_inputs(nu, a1)
    Da2 = Bessel_small_inputs(nu, a2)
    Db1 = Bessel_small_inputs(nu, b1)
    Db2 = Bessel_small_inputs(nu, b2)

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
