#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:52:37 2021

@author: pv
"""
# Geometric Parameters (Dimensional).

from numpy import pi

r_core = 1               # radius of core region
r_clad = 6 * r_core      # radius of cladding region
scale = r_core           # scaling factor

# Refractive indices

n1 = 1.48   # refractive index of core
n2 = 1.45   # refractive index of cladding material

# Physical Parameters (Dimensional).

e0 = 1
mu0 = 1
v0 = 1 / (e0 * mu0) ** .5

wl0 = .5  # wavelength in vacuum
freq = v0 / wl0
omega = 2 * pi * freq

e1 = n1 ** 2 * e0
e2 = n2 ** 2 * e0

k0 = 2 * pi / wl0
k1 = k0 * n1
k2 = k0 * n2

# Mesh Parameters. Non-Dimensional

clad_maxh = .1 * r_clad / scale
core_maxh = .06 * r_clad / scale

params = {

    'r_core': r_core,
    'r_clad': r_clad,
    'scale': scale,

    'n1': n1,
    'n2': n2,
    'wl0': wl0,

    'e0': e0,
    'mu0': mu0,
    'v0': v0,
    'freq': freq,
    'omega': omega,
    'k0': k0,
    'e1': e1,
    'e2': e2,
    'k1': k1,
    'k2': k2,

    'clad_maxh': clad_maxh,
    'core_maxh': core_maxh,
}
