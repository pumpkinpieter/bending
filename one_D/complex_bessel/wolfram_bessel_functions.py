#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 25 10:45:39 2021.

@author: pv
"""

import numpy as np
from wolframclient.evaluation import WolframLanguageSession
from wolframclient.language import wl

session = WolframLanguageSession()
# session.start()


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

#     if wl_Func == wl.BesselY:
#         raise ValueError("BesselY can't be wrapped.  If needed, \
# create from H1 and H2.")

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


# def Gamma(z):
#     """Wrap Gamma."""
#     z_itr = isiterable(z)
#     if z_itr:
#         z = np.array(z, dtype=np.complex128)
#         result = session.evaluate(wl.ReIm(wl.Gamma(z.tolist())))
#         result = np.array(result)
#         return result[..., 0] + 1j * result[..., 1]
#     else:
#         z = complex(z)
#         result = session.evaluate(wl.ReIm(wl.Gamma(z)))
#         result = np.array(result)
#         return result[0] + 1j * result[1]
