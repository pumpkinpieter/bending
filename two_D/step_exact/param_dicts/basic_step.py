#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:52:37 2021

@author: pv
"""
# Geometric Parameters (Dimensional).

r_core = 1e-6               # radius of core region
r_clad = 3 * r_core      # radius of cladding region
scale = r_core           # scaling factor

# Refractive indices

n_core = 1.48   # refractive index of core
n_clad = 1.45   # refractive index of cladding material

wavelength = .5e-6  # wavelength in vacuum

# Mesh Parameters. Non-Dimensional

clad_maxh = .05 * r_clad / scale
core_maxh = .03 * r_clad / scale

params = {

    'r_core': r_core,
    'r_clad': r_clad,
    'scale': scale,

    'n_core': n_core,
    'n_clad': n_clad,
    'wavelength': wavelength,

    'clad_maxh': clad_maxh,
    'core_maxh': core_maxh,
}
