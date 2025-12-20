
# Geometric Parameters.  Dimensional

p = 6                    # number of sides of polygonal lattice
layers = 2               # number of layers of lattice
skip = 2                 # number of layers to skip before beginning lattice
pattern = []             # pattern determining microstructure

Λ = 7e-6                             # separation between layers
r_tube = .5 * .4 * Λ                 # radius of inner tubes
r_core = .7 * (Λ * skip - r_tube)    # radius of (computational) core region
r_clad = (skip + layers + 2) * Λ   # radius of cladding, end of cladding region

t_poly = 0 * r_tube        # polymer jacket thickness
t_buffer = .5 * r_clad    # thickness of buffer region
t_outer = 1 * r_clad         # thickness of PML region

scale = r_core             # scaling factor


# Physical Parameters in Vacuum (Dimensional).

wavelength = 1.55e-6


# Refractive indices
# Here we need to introduce materials and Sellmeier

n_tube = 1.48                       # refractive index of tube material
n_clad = 1.45                       # refractive index of cladding material
n_core = n_clad                     # refractive index of core
n_poly = n_clad                        # refractive index of polymer
n_buffer = n_clad                       # refractive index of buffer region
n_outer = n_clad                         # refractive index of outer PML region
n0 = n_clad                              # base refractive index for V function


# PML Parameters
pml_type = 'radial'
min_square_buffer = .25

r_fiber = r_clad + t_poly  # end of fiber region, start buffer/pml region

# Mesh Parameters. Non-Dimensional

pml_maxh = .4 * r_fiber / scale
buffer_maxh = .8 * r_fiber / scale
tube_maxh = .5 * r_fiber / scale
clad_maxh = .8 * r_fiber / scale
poly_maxh = .4 * r_fiber / scale
core_maxh = .14 * r_fiber / scale


# Collect material info here.  Implement Sellmeier instead of lambda functions
material_dict = {'tube': {'domain': 1, 'max_h': tube_maxh,
                          'n': lambda x: n_tube},
                 'clad': {'domain': 2, 'max_h': clad_maxh,
                          'n': lambda x: n_clad},
                 'core': {'domain': 3, 'max_h': core_maxh,
                          'n': lambda x: n_core},
                 'poly': {'domain': 4, 'max_h': poly_maxh,
                          'n': lambda x: n_poly},
                 'buffer': {'domain': 5, 'max_h': buffer_maxh,
                            'n': lambda x: n_buffer},
                 'Outer': {'domain': 6, 'max_h': pml_maxh,
                           'n': lambda x: n_outer}
                 }

params = {

    'p': p,
    'layers': layers,
    'skip': skip,
    'pattern': pattern,
    'Λ': Λ,
    'r_tube': r_tube,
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
