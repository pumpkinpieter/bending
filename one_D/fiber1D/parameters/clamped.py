#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  5 23:57:10 2021.

@author: pv
"""

# Dimensional radii
r_core = 1e-6
r_clad = 17e-6

clamp_right = 205e-6
clamp_left = -45e-6

r_right = clamp_right + 15e-6
r_left = clamp_left - 15e-6

# Scaling factor
L = 1e-6

# Non-Dimensionalized radii
R_right = r_right/L
R_left = r_left/L
R_core = r_core/L
R_clad = r_clad/L
Clamp_right = clamp_right/L
Clamp_left = clamp_left/L

bdry_points = [R_left, Clamp_left, -R_clad, -R_core,
               R_core, R_clad, Clamp_right, R_right]

points_per_region = [500, 5000, 6000, 2000, 6000, 5000, 500]
regions = ['L_outer', 'air', 'clad', 'core', 'clad', 'air', 'R_outer']

mesh_dict = {'bdry_points': bdry_points,
             'points_per_region': points_per_region,
             'regions': regions
             }

n_core = 1.48
n_clad = 1.45
n_buffer = 1
n_outer = 1
n0 = 1
wavelength = 1.55e-6

refractive_index_dict = {'core': n_core,
                         'clad': n_clad,
                         'air': n_buffer,
                         'L_outer': n_outer,
                         'R_outer': n_outer
                         }

params = {
    'R_core': R_core,
    'R_clad': R_clad,
    'L': L,
    'Clamp_right': Clamp_right,
    'Clamp_left': Clamp_left,

    'bdry_points': bdry_points,
    'points_per_region': points_per_region,
    'regions': regions,
    'mesh_dict': mesh_dict,

    'n0': n0,
    'n_core': n_core,
    'n_clad': n_clad,
    'n_buffer': n_buffer,
    'wavelength': wavelength,
    'refractive_index_dict': refractive_index_dict
}
