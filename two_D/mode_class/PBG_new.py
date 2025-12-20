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


class PBG_new(Mode):
    """
    Create a Photonic Band Gap (PBG) fiber object.

    These types of fibers have a lattice like microstructure that can allow
    modes to be carried in a lower index core region.  It is also possible
    to model Photonic Crystal Fibers (PCFs) via this class using appropriate
    parameters.  The PBG object can then be used to find the modes of the
    associated fiber using methods from the parent class ModeSolver.

    Inputs for Constructor
    ----------
    fiber_param_dict : dict
        Dictionary of parameters needed to construct the fiber. These are
        set as attributes.

    Attributes
    ----------
    - p: int
        The number of sides of the polygonal lattice. Default is 6.
    - layers: int
        Number of layers of tubes forming microstructure region.
    - skip: int
        Number of layers skipped to make the core region. Does not subtract
        from total number of tubes forming microstructure region.
    - Λ: float
        Distance separating layers of tubes.
    - r_tube: float
        Radius of the tubes.
    - r_core: float
        Radius of the core region (formed by skipping layers).
    - r_fiber: float
        Radius of the fiber as a whole.  More generally this can be
        any radius after which refractive profile is homogeneous.
    - scale: float
        Factor by which to scale the fiber parameters to make a
        non-dimensional geometry.  Frequently chosen to make the core
        region unit radius.  Note: resetting scale does NOT reset attributes
        derived from it (including geo, mesh, V).  If you change the scale you
        need to rebuild the object.
    - n_tube, n_clad: float
        Refractive indices of the tube and cladding material respectively.
    - n_core, n_buffer, n_outer: float
        Refractive indices in the respective regions.
    - n0 : float
        Base refractive index used in the refractive index function V.
    - t_buffer, t_outer: float
        Thickness of the buffer and PML regions respectively.
    - alpha: float
        PML parameter.
    - pml_maxh, air_maxh, tube_maxh, clad_maxh, core_maxh: floats
        Maximum element diameter for mesh on respective regions.
    - R_fiber: float
        Non-Dimensional radius after which refractive index function is
        constant.
    - R, Rout: floats
        Non-Dimensional radii indicating the beginning and end of the PML
        region.
    - wavelength, k: floats
        Wavelength and wavenumber of light for which we seek modes. Setting
        wavelength automatically sets k and V (see below).
    - geo, mesh: NGsolve objects
        Geometry and mesh of fiber.
    - refractive_index_dict: dict
        Dictionary giving refractive index of fiber materials.
    - V: NGsolve CoefficientFunction object
        Coefficient function based on refractive index function N, used in
        differential equation to be solved.
    - N: NGsolve CoefficientFunction object
        The refractive index function of the fiber. Often referred to as 'n'
        in the literature. By default this is a piecewise constant function
        equal to the refractive index of the material. Can be updated to any
        desired coefficient function defined on the mesh materials.  To reset
        to original values use self.reset_N method.  Note: updating N updates
        V function.

    Methods
    -------
    See parent class Mode.

    """

    def __init__(self, parameter_dict, refine=0, curve=3):

        for key, value in parameter_dict.items():
            if key == 'wavelength':  # set later to update material properties
                pass
            else:
                setattr(self, key, value)

        # Create geometry
        self.create_geometry()
        self.create_mesh(refine=refine, curve=curve)

        # Set wavelength and base coefficent function (these then set k and V)
        self.wavelength = parameter_dict['wavelength']
        self.N = self.refractive_index_dict

        super(PBG_new, self).__init__()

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
        """Set base refractive coefficient function and V function."""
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
        self.create_mesh(refine=0, curve=3)

    def create_mesh(self, refine=0, curve=3):
        """Create mesh from geometry."""
        # Set materials and maxh

        for material, info in self.material_dict.items():
            self.geo.SetMaterial(info['domain'], material)
            self.geo.SetDomainMaxH(info['domain'], info['max_h'])

        print("Generating mesh.")
        self.mesh = Mesh(self.geo.GenerateMesh())
        print("Mesh created.")
        # Set refinement counter
        self.refinements = 0
        self.refine(n=refine, curve=curve)

    def refine(self, n=1, curve=3):
        """Refine mesh n times."""
        self.refinements += n
        for i in range(n):
            self.mesh.ngmesh.Refine()
            self.mesh.ngmesh.SetGeometry(self.geo)
            self.mesh = Mesh(self.mesh.ngmesh.Copy())
        self.curve(curve)

    def curve(self, curve=3):
        self.mesh.Curve(curve)

    def create_geometry(self, hexcore=True):
        """
        Construct and return Non-Dimensionalized geometry.

        Parameters
        ----------
        Λ : float
            Distance between layers of tubes (Dimensional).
        r : float
            Radius of tubes (Dimensional).
        r_fiber : int or float
            Radius of fiber (Dimensional).
        r_poly: int or float
            Radius at which to begin polymer
        r_pml : int or float
            Radius at which to begin PML (Dimensional).
        r_out : int or float
            Radius at which to end PML (Dimensional).
        scale : float, optional
            Physical scale factor.
        layers : int, optional
            Number of layers of tubes. The default is 6.
        skip : int, optional
            Number of layers to skip to create core region. Note that this \
            does not reduce the number of layers created as determined by\
            the variable "layers." The default is 1.
        p : int, optional
            Number of sides of polygon determining lattice. The default is 6.
        pattern : list, optional
            List of 0's and 1's determining pattern of tubes. The default is
            [].
        rot: float, optional
            Rotate mesh by 'rot' radians. The default is zero.
        hexcore: boolean, optional
            Create hexagonal core region.  If set to false a circular core
            region is created.  For a hexagonal core, the radius is defined
            as the distance from the center to a vertex of the hexagon, and
            the value used for this is r_core. The default is True.
        pml_type: string, optional
            Determine geometrical type of pml. Options are 'radial' or
            'square'. If square is chosen, buffer region must be included, and
            this is ensured using the square_buffer parameter.  Default is
            'radial'.
        square_buffer: float, optional
            Enforce buffer thickness for square pml.  If provided radius of
            fiber and radius of buffer are equal, this will add a square
            buffer region with minimal distance to the fiber of
            square_buffer * R_fiber.  The default of .5 ensures buffer region
            is at least half a fiber radius separated from the fiber itself.

        Returns
        -------
        geo : netgen.libngpy._geom2d.SplineGeometry
            Completed geometry.
        """
        self.geo = geom2d.SplineGeometry()
        self.r_fiber = self.r_clad + self.t_poly

        Λ, r_tube, r_clad = self.Λ,  self.r_tube, self.r_clad
        r_fiber, scale, r_core = self.r_fiber, self.scale, self.r_core
        layers, skip, p, pattern = self.layers, self.skip, self.p, self.pattern

        # Non-Dimensionalize needed physical parameters
        Λ /= scale
        R_tube = r_tube / scale
        R_clad = r_clad / scale
        R_fiber = r_fiber / scale

        # get domain indices from material dictionary
        core_domain = self.material_dict['core']['domain']
        clad_domain = self.material_dict['clad']['domain']
        poly_domain = self.material_dict['poly']['domain']
        buffer_domain = self.material_dict['buffer']['domain']
        outer_domain = self.material_dict['Outer']['domain']

        # Create core region
        if skip == 0 or r_core == 0:
            pass

        elif hexcore:
            R_core = r_core / scale
            coords = [(R_core * np.cos(i * 2 * np.pi / p),
                       R_core * np.sin(i * 2 * np.pi / p))
                      for i in range(p)]
            pts = [self.geo.AppendPoint(x, y) for x, y in coords]

            for i in range(p - 1):
                self.geo.Append(["line", pts[i], pts[i+1]],
                                bc='computational_core_cladding_interface',
                                leftdomain=core_domain,
                                rightdomain=clad_domain)

            self.geo.Append(["line", pts[-1], pts[0]],
                            bc='computational_core_cladding_interface',
                            leftdomain=core_domain,
                            rightdomain=clad_domain)

        else:
            R_core = r_core / scale
            self.geo.AddCircle(c=(0, 0), r=R_core, leftdomain=core_domain,
                               rightdomain=clad_domain,
                               bc='computational_core_cladding_interface')

        # Add the layers of tubes
        for i in range(layers):

            index_layer = skip + i
            Ri = index_layer * Λ

            if len(pattern) > 0:
                self.add_layer(R_tube, Ri, p=p, innerpoints=index_layer-1,
                               mask=pattern[i])
            else:
                self.add_layer(R_tube, Ri, p=p, innerpoints=index_layer-1)

        if self.pml_type == 'square' or self.t_buffer != 0:  # yes buffer

            if R_clad == R_fiber:  # no polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=buffer_domain,
                                   bc='fiber_boundary')

            else:  # yes polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=poly_domain,
                                   bc='cladding_polymer_interface')
                self.geo.AddCircle(c=(0, 0), r=R_fiber, leftdomain=poly_domain,
                                   rightdomain=buffer_domain,
                                   bc='fiber_boundary')

        else:  # no buffer

            if R_clad == R_fiber:  # no polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=outer_domain,
                                   bc='fiber_boundary')

            else:  # yes polymer
                self.geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=clad_domain,
                                   rightdomain=poly_domain,
                                   bc='cladding_polymer_interface')
                self.geo.AddCircle(c=(0, 0), r=R_fiber, leftdomain=poly_domain,
                                   rightdomain=outer_domain,
                                   bc='fiber_boundary')
        self.add_pml()

    def add_layer(self, r, R, p=6, innerpoints=0, mask=None):
        """
        Add a single layer of small circles of radius r at vertices of p-sided\
        polygon (inscribed in circle of radius R) to geometry geo.

        If innerpoints is greater than zero, also adds circles along edges of
        polygon.

        Parameters
        ----------
        r : float
            Small circle radius.
        R : float
            Large circle radius.
        p : int, optional
            Number of sides of polygon. The default is 6.
        innerpoints : int, optional
            Number of points on each edge (excluding vertices). The default
            is 0.
        mask : list, optional
            List of zeros and ones. Used to form pattern. The default is None.

        Raises
        ------
        ValueError
            Number of polygon sides must be at least 2.

        """
        if p == 0 or p == 1:
            raise ValueError("Please specify a p of 2 or greater.")

        # core_domain = self.material_dict['core']['domain']
        clad_domain = self.material_dict['clad']['domain']
        tube_domain = self.material_dict['tube']['domain']

        if R == 0:         # zero big radius draws circle at origin
            self.geo.AddCircle(c=(0, 0), r=r, leftdomain=tube_domain,
                               rightdomain=clad_domain,
                               bc='core_cladding_interface')

        else:

            # Create lists of x and y coordinates
            xs = []
            ys = []

            for i in range(p):

                # Get vertex points of polygon

                x0, y0 = R * np.cos(i * 2 * np.pi / p), R * \
                    np.sin(i * 2 * np.pi / p)
                x1, y1 = R * np.cos((i + 1) * 2 * np.pi / p), R * \
                    np.sin((i + 1) * 2 * np.pi / p)

                for s in range(innerpoints + 1):

                    # Interpolate between vertices to get innerpoints

                    t = s * 1 / (innerpoints + 1)
                    xs.append((1 - t) * x0 + t * x1)
                    ys.append((1 - t) * y0 + t * y1)

            if mask is not None:

                # Mask out unwanted points
                xs = list(np.array(xs)[np.where(mask)])
                ys = list(np.array(ys)[np.where(mask)])

            for x, y in zip(xs, ys):

                # Add the circles
                self.geo.AddCircle(c=(x, y), r=r, leftdomain=tube_domain,
                                   rightdomain=clad_domain,
                                   bc='microtube_cladding_interface')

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
