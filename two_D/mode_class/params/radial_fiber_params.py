
# Geometric Parameters.  Dimensional

r_core = 1.25e-5         # radius of core region
r_clad = 3.5e-5   # radius of cladding, end of cladding region

t_poly = 0 * r_core        # polymer jacket thickness
t_buffer = 0 * r_clad      # thickness of buffer region
t_outer = 1/4 * r_clad       # thickness of PML region

scale = 1.25e-5             # scaling factor


# Physical Parameters in Vacuum (Dimensional).

wavelength = 1.064e-6


# Refractive indices
# Here we need to introduce materials and Sellmeier

n_core = 1.450971                # refractive index of core
NA = .06
n_clad = (n_core**2-NA**2)**.5   # refractive index of cladding material
n_poly = n_clad                  # refractive index of polymer
n_buffer = n_clad                 # refractive index of buffer region
n_outer = n_clad                  # refractive index of outer PML region
n0 = n_clad                       # base refractive index for V function


# PML Parameters
pml_type = 'radial'
min_square_buffer = .25

r_fiber = r_clad + t_poly  # end of fiber region, start buffer/pml region

# Mesh Parameters. Non-Dimensional

core_maxh = .4 * r_fiber / scale
clad_maxh = .5 * r_fiber / scale
poly_maxh = .4 * r_fiber / scale
buffer_maxh = .5 * r_fiber / scale
pml_maxh = .5 * r_fiber / scale


# Collect material info here.  Implement Sellmeier instead of lambda functions
material_dict = {
    'core': {'domain': 1, 'max_h': core_maxh, 'n': lambda x: n_core},
    'clad': {'domain': 2, 'max_h': clad_maxh, 'n': lambda x: n_clad},
    'poly': {'domain': 3, 'max_h': poly_maxh, 'n': lambda x: n_poly},
    'buffer': {'domain': 4, 'max_h': buffer_maxh, 'n': lambda x: n_buffer},
    'Outer': {'domain': 5, 'max_h': pml_maxh, 'n': lambda x: n_outer}
}

params = {

    'r_clad': r_clad,
    'r_core': r_core,
    'scale': scale,
    'n0': n0,
    'wavelength': wavelength,

    't_buffer': t_buffer,
    't_poly': t_poly,
    't_outer': t_outer,
    'pml_type': pml_type,
    'min_square_buffer': min_square_buffer,

    'material_dict': material_dict
}
