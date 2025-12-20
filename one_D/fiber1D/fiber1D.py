#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 13 20:40:22 2021.

@author: pv

Class for modeling fibers with 1D transverse plane.
"""
import numpy as np
import ngsolve as ng
import matplotlib.pyplot as plt
import copy

from netgen.meshing import Mesh, MeshPoint, Element1D, Element0D
from netgen.csg import Pnt
from ngsolve import dx, ds, grad
from pyeigfeast.spectralproj.ngs import SpectralProjNGPoly
from pyeigfeast.spectralproj.ngs import NGvecs


class fiber1D():
    """Class to model fibers with 1D transverse plane."""

    def __init__(self, fiber_param_dict):

        for key, value in fiber_param_dict.items():
            if key == 'wavelength':  # bypass setting properties
                pass
            elif key == 'mesh_dict':
                pass
            else:
                setattr(self, key, value)

        # Set mesh_dict, wavelength and N, which sets mesh, k and V
        self.orig_mesh_dict = copy.deepcopy(fiber_param_dict['mesh_dict'])
        self.orig_ref_idx_dict = copy.deepcopy(
            fiber_param_dict['refractive_index_dict'])
        self.mesh_dict = copy.deepcopy(fiber_param_dict['mesh_dict'])
        self.wavelength = fiber_param_dict['wavelength']
        self.N = self.refractive_index_dict

    @property
    def wavelength(self):
        """Get wavelength."""
        return self._wavelength

    @wavelength.setter
    def wavelength(self, lam):
        self._wavelength = lam
        self.k = 2 * np.pi / self._wavelength
        try:
            self.V = self.set_V(self.N, self.k)
        except AttributeError:
            pass

    @property
    def mesh_dict(self):
        """Get mesh dictionary."""
        return self._mesh_dict

    @mesh_dict.setter
    def mesh_dict(self, mesh_dictionary):
        """Set mesh dictionary and build mesh."""
        self._mesh_dict = mesh_dictionary
        self.mesh = ng.Mesh(self.make1Dmesh(self._mesh_dict))
        try:
            self.N = self.refractive_index_dict
        except AttributeError:
            pass
        except KeyError:
            raise ValueError("A Key Error occured when setting your refractive\
 index dictionary.  If adding a new region, update the refractive index\
 dictionary to include it.")

        bdpts = mesh_dictionary['bdry_points']
        self.interval_lengths = np.array(
            [bdpts[i+1]-bdpts[i] for i in range(len(bdpts)-1)])
        self.ratios = np.array(
            mesh_dictionary['points_per_region'])/self.interval_lengths

        # Set useful plotting attributes
        self.Left = self._mesh_dict['bdry_points'][0]
        self.Right = self._mesh_dict['bdry_points'][-1]
        self.xs = [v.point[0] for v in self.mesh.vertices]
        self.mips = self.mesh(self.xs)

    def reset_fiber(self):
        """Reset fiber to original input parameters."""
        self.mesh_dict = copy.deepcopy(self.orig_mesh_dict)
        self.refractive_index_dict = copy.deepcopy(self.orig_ref_idx_dict)

    @property
    def N(self):
        """Get N."""
        return self._N

    @N.setter
    def N(self, ref_coeff_info):
        """Set base refractive coefficient function."""
        if type(ref_coeff_info) == dict:
            mats = self.mesh.GetMaterials()
            self._N = ng.CoefficientFunction(
                [ref_coeff_info[mat] for mat in mats])

        elif type(ref_coeff_info) == ng.CoefficientFunction:
            self._N = ref_coeff_info

        else:
            raise NotImplementedError("Only dictionaries or coefficient\
                                      functions can be used to set base\
                                    refractive index function N.")
        # Set V function based on new N.
        self.V = self.set_V(self._N, self.k)

    def set_V(self, N, k):
        """Set coefficient function (V) for mesh."""
        V = (self.L * k) ** 2 * (self.n0 ** 2 - N ** 2)
        return V

    def reset_N(self):
        """Reset N to piecewise constant refractive index function."""
        self.N = self.refractive_index_dict

    def refine(self, n=1):
        """Refine mesh."""
        d = self.mesh_dict
        pts = d['points_per_region']
        for i in range(n):
            pts = [int(2 * p + 1) for p in pts]
        d['points_per_region'] = pts
        self.mesh_dict = d

    def make1Dmesh(self, mesh_dict):
        """Create a 1-dimensional mesh with multiple regions defined by a mesh\
        dictionary.

        Inputs
        ------
        mesh_dict: dict
            A dictionary of information determining the structure of the 1-d
            mesh. Dictionary should have the keys "regions", "bdry_points", and
            "points_per_region" which deliver lists.  The "bdry_points"
            enumerate the
            points defining the regions of the mesh, "regions" gives region
            names associated to interval between key points, and
            "points_per_region" details how many points the interior of each
            region receives.  For example, the dictionary:

            mesh_dict = {"bdry_points" : [1, 2, 3, 4],
                         "points_per_region" : [10, 20, 10],
                         "regions": ["cladding", "core", "cladding"]}

            corresponds to a 1-d mesh with endpoints 1 and 4, with a cladding
            region between 1 and 2, a core region between 2 and 3 and a
            continuation of the cladding region between 3 and 4.  The cladding
            regions each have 10 interior meshpoints, while the core region
            has 20 interior meshpoints.

        Returns
        -------
        m: netgen.libngpy._meshing.Mesh

            A 1-dimensional mesh.

        """
        m = Mesh(dim=1)

        bdry_points = mesh_dict["bdry_points"]
        Ns = mesh_dict["points_per_region"]
        regions = mesh_dict["regions"]

        region_indices = []
        oldreg = []

        # Create list of indices of regions (each netgen region has an index)
        for reg in regions:
            if reg not in oldreg:       # Create new region and append index.
                idx = m.AddRegion(reg, dim=1)
                region_indices.append(idx)
                oldreg.append(reg)
            else:                       # If already created append old index
                old_idx = region_indices[oldreg.index(reg)]
                region_indices.append(old_idx)

        point_list = []
        region_list = []

        # Create list of points as floats and associate a region to each

        for i in range(len(bdry_points)-1):
            for val in list(np.linspace(bdry_points[i], bdry_points[i+1],
                                        Ns[i]+2)[:-1]):
                point_list.append(val)
                region_list.append(region_indices[i])

        point_list.append(bdry_points[-1])  # Append right endpoint

        pnums = []

        # Create netgen meshpoints and collect indices
        for i in range(len(point_list)):
            pnums.append(m.Add(MeshPoint(Pnt(point_list[i], 0, 0))))

        # Create 1-D elements and associate region to each one.
        for i in range(len(point_list) - 1):
            m.Add(Element1D([pnums[i], pnums[i+1]], index=region_list[i]))

        # Create left and right boundaries
        idx_left = m.AddRegion("left", dim=0)
        idx_right = m.AddRegion("right", dim=0)

        m.Add(Element0D(pnums[0], index=idx_left))
        m.Add(Element0D(pnums[-1], index=idx_right))
        return m

    def modes(self, center, rad, p, nspan=5, npts=8, rhoinv=0.0,
              quadrule='circ_trapez_shift', seed=1, contourquad=None,
              inverse=None, stop_tol=1e-13, nrestarts=1, niterations=50):
        """Find fiber modes using polynomial feast.

        Solves u'' + Vu = -Z^2u on mesh with boundary conditions ensuring
        solution is outgoing.

        Inputs
        ------
        center, rad: center and radius of contour in which to look for
        eigenvalues.

        p: polynomial degree of underlying H1 space on mesh.

        All other inputs are either feast keyword arguments or spectral
        projector class arguements.

        Returns
        -------
        z: array of eigenvalues.

        yr: array of eigenvectors.

        fes: underlying finite element space.  Used for normalization of
        solutions.

        """
        # Set up weak form
        fes = ng.H1(self.mesh, order=p, complex=True)
        u, v = fes.TnT()
        a = ng.BilinearForm(fes, check_unused=False)
        a += (grad(u) * grad(v) + self.V * u * v) * dx

        b = ng.BilinearForm(fes, check_unused=False)
        b += -1j * u * v * ds(definedon='right')
        b += -1j * u * v * ds(definedon='left')

        c = ng.BilinearForm(fes, check_unused=False)
        c += -u * v * dx

        # Create matrices and associated polynomial spectral projector
        a.Assemble()
        b.Assemble()
        c.Assemble()
        P = SpectralProjNGPoly([a, b, c], fes, rad, center, npts=npts,
                               quadrule=quadrule, contourquad=contourquad,
                               inverse=inverse)

        # create larger fes space for linearized problem
        V2 = ng.FESpace([fes, fes])
        u0, u1 = V2.TrialFunction()
        v0, v1 = V2.TestFunction()
        B = ng.BilinearForm(V2, check_unused=False)
        B += (u0 * v0 + u1 * v1) * dx
        B.Assemble()

        # Set up vectors and run feast
        Y = NGvecs(V2, nspan, M=B.mat)
        Yl = Y.create()
        Y.setrandom(seed=seed)
        Yl.setrandom(seed=seed)

        z, Y, history, _ = P.feast(Y, Yl=Yl, hermitian=False,
                                   stop_tol=stop_tol,
                                   check_contour=2,
                                   niterations=niterations,
                                   nrestarts=nrestarts)
        yr = P.first(Y)

        return z, yr, fes, history, P

    def elliptical_contour_imag(self, center, rad, npts, rhoinv):
        """Create custom quadrature rule for feast.

        Returns dictionary contourquad.
        """
        if rhoinv <= 0:
            raise ValueError('Ellipse contour needs 1 >= rhoinv > 0.')

        n = npts + (npts % 2)
        theta = np.linspace(0, 2 * np.pi, num=n, endpoint=False)
        dtheta = (2 * np.pi) / n
        theta += 0.5 * dtheta
        rho = 1 / rhoinv

        eta = 2 * rad / (rho + rhoinv)
        z = center + 1j * eta * 0.5 \
            * (rho * np.exp(1j*theta) + rhoinv * np.exp(-1j*theta))
        w = 1j * (eta * 0.5 / n)  \
            * (rho * np.exp(1j*theta) - rhoinv * np.exp(-1j*theta))

        quadrule = 'ellipse_trapez_shift_imag'

        def within_ellipse(z, c=center, r=rad, rho=rho, rhoinv=rhoinv):
            """Determine if z is within ellipse."""
            z0 = z - c
            z0 *= -1j
            xshift = z0.real
            yshift = z0.imag
            e = (rho - rhoinv) / (rho + rhoinv)
            return (xshift / r)**2 + (yshift / (r * e))**2 - 1 < 0

        contourquad = {'z': z, 'w': w,
                       'within': within_ellipse, 'quadrule': quadrule}

        return contourquad

    def beta(self, z):
        """Find beta from z."""
        beta2 = (self.k**2 * self.L**2 * self.n0**2 - z**2) / self.L**2
        beta = np.sqrt(beta2)
        return beta

    def CL(self, beta):
        """Get confinement loss from beta."""
        CL = 20 * beta.imag/np.log(10)
        return CL

    def z_from_beta(self, beta):
        """Get z from beta."""
        z2 = self.L**2 * ((self.n0 * self.k)**2 - beta**2)
        return np.sqrt(z2)

    def normalize(self, z, y, fes, vec=True):
        """Normalize complex input function y to square norm 1.

        Second parameter is associated eigenvalue, which should be complex.
        If vec = False, returns complex scaled function y with square norm 1
        as a grid function.  If vec = True, returns squared intensity of y with
        norm 1 as an array.

        If z has negative imaginary part, returns grid function without
        scaling.
        """
        gfu = ng.GridFunction(fes)

        # If function not normalizable, return unscaled intensity profile
        if z.imag < -1e-14:

            gfu.Set(y)
            if vec is True:
                y_pts = np.array(gfu(self.mips), dtype=complex)
                I2 = y_pts * y_pts.conjugate()
                return I2.real
            else:
                return np.array(gfu(self.mips), dtype=complex)

        Y = y.Norm()**2

        # Inner square integral
        inner_int = ng.Integrate(Y, self.mesh)

        # Outer square integral (based on exponential integral formula)
        outer_int = (1/(2 * z.imag)) * (Y(self.mesh(self.Right)) +
                                        Y(self.mesh(self.Left)))

        factor = inner_int + outer_int
        gfu.Set((1/np.sqrt(factor)) * y)

        if vec is True:
            y_pts = np.array(gfu(self.mips), dtype=complex)
            I2 = y_pts * y_pts.conjugate()
            return I2.real
        else:
            return gfu

    def plotsol(self, z, y, fes, figsize=(9, 6), plotV=True,
                R_bend=None, title=None, plot_core=False,):
        """Plot solution y with eigenvalue z."""
        plt.figure(figsize=figsize)
        v = self.normalize(z, y, fes, vec=True)
        M = np.max(v)
        plt.plot(self.xs, v)
        plt.grid()
        plt.ylim(-.1 * M, 1.2 * M)
        plt.xlim(self.xs[0], self.xs[-1])
        plt.plot([self.xs[0], self.xs[-1]], [0, 0], color='black',
                 linewidth=1)

        if title is not None:
            plt.title(title)

        if plotV:
            V_plot = np.array(-self.V(self.mips))
            plt.plot(self.xs, .5 * M * V_plot / np.max(V_plot), '--')

        if plot_core:
            xx = np.array([self.R_core, self.R_core])
            yy = np.array([-.1 * M, 1.2 * M])
            plt.plot(-xx, yy, color='orange', linestyle='--', linewidth=1.5)
            plt.plot(xx, yy, color='orange', linestyle='--', linewidth=1.5)

        if R_bend is not None:
            ts = np.linspace(-np.pi/2, np.pi/2, 500)
            c1x = (R_bend - self.R_clad) * np.cos(ts) - R_bend
            c1y = (R_bend - self.R_clad) * np.sin(ts)
            c2x = (R_bend + self.R_clad) * np.cos(ts) - R_bend
            c2y = (R_bend + self.R_clad) * np.sin(ts)
            plt.plot(c1x, c1y, color='orange', linestyle='--', linewidth=1.5)
            plt.plot(c2x, c2y, color='orange', linestyle='--', linewidth=1.5)

    def multiplot(self, zs, ys, fes, figsize=(9, 6), plotV=True, title=None,
                  cmap=None):
        """Plot multiple solutions on one graph."""
        plt.figure(figsize=figsize)
        ax = plt.gca()
        M = 0
        for i in range(len(zs)):
            v = self.normalize(zs[i], ys[i], fes, vec=True)
            m = np.max(v)
            if m > M:
                M = m
            if cmap is not None:
                ax.plot(self.xs, v, color=cmap[i])
            else:
                ax.plot(self.xs, v)

        plt.ylim(-.1 * M, 1.2 * M)

        if title is not None:
            plt.title(title)

        if plotV:
            V_plot = np.array(-self.V(self.mips))
            plt.plot(self.xs, .5 * M * V_plot / np.max(V_plot), '--')

    def plotV(self, figsize=(9, 6)):
        """Plot V function."""
        plt.figure(figsize=figsize)
        V_plot = self.V(self.mips)
        plt.plot(self.xs, np.array(V_plot), '--')

    def plotN(self, figsize=(9, 6)):
        """Plot refractive index function N."""
        plt.figure(figsize=figsize)
        N_plot = self.N(self.mips)
        plt.plot(self.xs, np.array(N_plot), '--')

    def plotCF(self, *C, figsize=(9, 6), plotV=False, title=None, labels=None):
        """Plot coefficient functions *C."""
        plt.figure(figsize=figsize)
        ax = plt.gca()
        for i, C in enumerate(C):
            C_plot = C(self.mips)
            line, = ax.plot(self.xs, np.array(C_plot), '--')
            if labels is not None:
                line.set_label(labels[i])
        if labels is not None:
            ax.legend()
        if title is not None:
            plt.title(title)
        if plotV:
            V_plot = np.array(-self.V(self.mips))
            plt.plot(self.xs, 1.1 * V_plot / np.max(V_plot), '--')

    def plotCircle(self, R_bend, figsize=(9, 6)):
        """Plot coefficient function C."""
        plt.figure(figsize=figsize)

        ts = np.linspace(-np.pi/2, np.pi/2, 500)
        c1x = (R_bend - self.R_clad) * np.cos(ts) - R_bend
        c1y = (R_bend - self.R_clad) * np.sin(ts)
        c2x = (R_bend + self.R_clad) * np.cos(ts) - R_bend
        c2y = (R_bend + self.R_clad) * np.sin(ts)
        plt.axis('equal')

        plt.plot(c1x, c1y, 'g--')
        plt.plot(c2x, c2y, 'g--')
        plt.xlim(-2 * self.R_clad, 2 * self.R_clad)
        plt.ylim(-10 * self.R_clad, 10 * self.R_clad)
