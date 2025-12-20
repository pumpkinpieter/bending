#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:52:37 2021

@author: pv
"""
# Geometric Parameters (Dimensional).

r_core = 1.8984920634920637e-6 * 15               # radius of core region
r_clad = 2 * r_core      # radius of cladding region
scale = 15e-6          # scaling factor

# Refractive indices

n_core = 1.00027717  # refractive index of core
n_clad = 1.4388164768221814   # refractive index of cladding material

wavelength = 1.8e-6  # wavelength in vacuum

# Mesh Parameters. Non-Dimensional

core_maxh = .01 * r_clad / scale
clad_maxh = .01 * r_clad / scale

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
