#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 16 18:48:03 2022

@author: pv

"""
import netgen.geom2d as geom2d
from ngsolve import Mesh, CoefficientFunction
import numpy as np
from bending.two_D.mode_class.Mode import Mode


class RadialFiber(Mode):
    """
    Create a radial fiber.

    Simple circular core fiber with cladding and optional polymer regions.

    Inputs for Constructor
    ----------
    parameter_dict : dict
        Dictionary of parameters needed to construct the fiber. These are
        set as attributes.
    """

    def __init__(self, parameter_dict, ref=0, curve=3):

        for key, value in parameter_dict.items():
            if key == 'wavelength':  # set later to update material properties
                pass
            else:
                setattr(self, key, value)

        # Create geometry
        self.create_geometry()
        self.refinements = 0
        self.create_mesh(ref=ref, curve=curve)

        # Set wavelength and base coefficent function (these then set k and V)
        self.wavelength = parameter_dict['wavelength']
        self.N = self.refractive_index_dict
        self.index = self.N

        super(RadialFiber, self).__init__()

    @property
    def wavelength(self):
        """Get wavelength."""
        return self._wavelength

    @wavelength.setter
    def wavelength(self, lam):
        """ Set wavelength and associated material parameters."""
        self._wavelength = lam
        self.k0 = 2 * np.pi / self._wavelength

        self.refractive_index_dict = {}

        for mat, info in self.material_dict.items():
            self.refractive_index_dict[mat] = info['n'](lam)
            setattr(self, 'n_' + mat, info['n'](lam))
        try:
            self.N = self.N(self.refractive_index_dict)
        except AttributeError:
            pass

    @property
    def N(self):
        """Get N."""
        return self._N

    @N.setter
    def N(self, ref_coeff_info):
        """Set base refractive coefficient function."""
        if type(ref_coeff_info) == dict:
            mats = self.mesh.GetMaterials()
            self._N = CoefficientFunction(
                [ref_coeff_info[mat] for mat in mats])

        elif type(ref_coeff_info) == CoefficientFunction:
            self._N = ref_coeff_info

        else:
            raise NotImplementedError("Only dictionaries or coefficient\
                                      functions can be used to set base\
                                    refractive index function N.")
        self.V = (self.scale * self.k0)**2 * (self.n0 ** 2 - self.N ** 2)

    def reset_N(self):
        """Reset N to piecewise constant refractive index function."""
        self.N = self.refractive_index_dict

    def reset_mesh(self):
        """Reset mesh to current stored parameters."""
        self.create_geometry()
        self.create_mesh(ref=0, curve=3)

    def create_mesh(self, ref=0, curve=3):
        """Create mesh from geometry."""
        
        # Set materials and maxh
        for material, info in self.material_dict.items():
            self.geo.SetMaterial(info['domain'], material)
            self.geo.SetDomainMaxH(info['domain'], info['max_h'])

        print("Generating mesh.")
        self.mesh = Mesh(self.geo.GenerateMesh())
        print("Mesh created.")

        self.refine(n=ref, curve=curve)

    def refine(self, n=1, curve=3):
        """Refine mesh n times."""
        self.refinements += n
        for i in range(n):
            self.mesh.ngmesh.Refine()
            self.mesh.ngmesh.SetGeometry(self.geo)
            self.mesh = Mesh(self.mesh.ngmesh.Copy())
        self.mesh.Curve(curve)

    def create_geometry(self):
        """Construct and return Non-Dimensionalized geometry."""
        self.geo = geom2d.SplineGeometry()
        self.r_fiber = self.r_clad + self.t_poly

        r_core, r_clad = self.r_core, self.r_clad
        r_fiber, scale = self.r_fiber, self.scale

        # Non-Dimensionalize needed physical parameters
        R_core = r_core / scale
        R_clad = r_clad / scale
        R_fiber = r_fiber / scale

        # get domain indices from material dictionary
        core_domain = self.material_dict['core']['domain']
        clad_domain = self.material_dict['clad']['domain']
        poly_domain = self.material_dict['poly']['domain']
        buffer_domain = self.material_dict['buffer']['domain']
        outer_domain = self.material_dict['Outer']['domain']

        self.geo.AddCircle(c=(0, 0), r=R_core, leftdomain=core_domain,
                           rightdomain=clad_domain,
                           bc='core_cladding_interface')

        if self.pml_type == 'square' or self.t_buffer != 0:  # yes buffer

            if R_clad == R_fiber:  # no polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=buffer_domain,
                                   bc='cladding_buffer_interface')

            else:  # yes polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=poly_domain,
                                   bc='cladding_polymer_interface')
                self.geo.AddCircle(c=(0, 0), r=R_fiber, leftdomain=poly_domain,
                                   rightdomain=buffer_domain,
                                   bc='polymer_buffer_interfac')

        else:  # no buffer

            if R_clad == R_fiber:  # no polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=outer_domain,
                                   bc='cladding_pml_interface')

            else:  # yes polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=poly_domain,
                                   bc='cladding_polymer_interface')
                self.geo.AddCircle(c=(0, 0), r=R_fiber, leftdomain=poly_domain,
                                   rightdomain=outer_domain,
                                   bc='polymer_pml_interface')
        self.add_pml()

    def add_pml(self):
        """Add pml to geometry."""

        self.R_fiber = self.r_fiber / self.scale

        self.T_buffer = self.t_buffer / self.scale
        self.T_outer = self.t_outer / self.scale

        if self.T_buffer == 0 and self.pml_type == 'square':
            # buffer required for square pml
            self.T_buffer = self.min_square_buffer * self.R_fiber

        if self.T_outer == 0:  # enforce Outer region
            self.T_outer += .5 * self.R_fiber

        self.R = self.R_fiber + self.T_buffer
        self.Rout = self.R + self.T_outer

        buffer_domain = self.material_dict['buffer']['domain']
        outer_domain = self.material_dict['Outer']['domain']

        pml_type = self.pml_type

        if pml_type == 'radial':

            if self.R_fiber == self.R:  # No buffer layer

                self.geo.AddCircle(c=(0, 0), r=self.Rout,
                                   leftdomain=outer_domain,
                                   bc="OuterCircle")

            else:  # Buffer layer

                self.geo.AddCircle(c=(0, 0), r=self.R,
                                   leftdomain=buffer_domain,
                                   rightdomain=outer_domain,
                                   bc='buffer_pml_interface')
                self.geo.AddCircle(c=(0, 0), r=self.Rout,
                                   leftdomain=outer_domain,
                                   bc="OuterCircle")

        elif pml_type == 'square':

            self.geo.AddRectangle((-self.R, -self.R),
                                  (self.R, self.R),
                                  leftdomain=buffer_domain,
                                  rightdomain=outer_domain,
                                  bc='buffer_pml_interface')
            self.geo.AddRectangle((-self.Rout, -self.Rout),
                                  (self.Rout, self.Rout),
                                  leftdomain=outer_domain,
                                  bc='OuterCircle')
        else:
            raise NotImplementedError('PML type must be square or radial')
