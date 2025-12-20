#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 17 18:02:48 2021

@author: pv
"""

import netgen.geom2d as geom2d
import ngsolve as ng
import numpy as np
from scipy.special import jv, jvp, h1vp, hankel1, h2vp, hankel2
from bending.two_D.step_exact.step_exact_utility_functions import r, theta, \
    Jv, Hankel1, Hankel2, Jvp, Hankel1p, Jvpp, Hankel1pp, Hankel2p, Hankel2pp
from ngsolve import x, y, exp, CoefficientFunction


class StepExact():
    """
    Create a radial step index fiber object.

    This is a very basic step index fiber with radial core and cladding.  Used
    only to find exact modes with Marcuse method.  The exact betas are found
    using the material interface matching conditions.  These betas then allow
    us to find the exact modes.  The geometry and mesh are used to display
    the mode functions, but are not otherwised used (no finite element methods
    etc).  Again to stress: these are the analytic modes, exact. Not numerical.

    Inputs for Constructor
    ----------
    fiber_param_dict : dict
        Dictionary of parameters needed to construct the fiber. These are
        set as attributes.

    Attributes
    ----------
    - r_core: float
        Radius of the core region.
    - r_clad: float
        Radius to end cladding.
    - scale: float
        Factor by which to scale the fiber parameters to make a
        non-dimensional geometry.  Frequently chosen to make the core
        region unit radius.  Note: resetting scale does NOT reset attributes
        derived from it (including geo, mesh, V).  If you change the scale you
        need to rebuild the object.
    - n_core, n_clad: float
        Refractive indices of the core and cladding material respectively.
    - core_maxh, clad_maxh: floats
        Maximum element diameter for mesh on respective regions.
    - wavelength, k0: floats
        Vacuum wavelength and wavenumber.
    - geo, mesh: NGsolve objects
        Geometry and mesh of fiber.
    - refractive_index_dict: dict
        Dictionary giving refractive index of fiber materials.
    - N: NGsolve CoefficientFunction object
        The refractive index function of the fiber. Often referred to as 'n'
        in the literature. By default this is a piecewise constant function
        equal to the refractive index of the material. Can be updated to any
        desired coefficient function defined on the mesh materials.

    """

    def __init__(self, params):

        self.e0 = 1
        self.mu0 = 1
        self.v0 = 1 / (self.e0 * self.mu0) ** .5

        for key, value in params.items():
            if key in ['wavelength', 'n_core', 'n_clad']:
                pass
            setattr(self, key, value)

        # Create geometry
        self.geo = self.geometry(self.r_core, self.r_clad, self.scale)

        # Create Mesh
        self.mesh = self.create_mesh()
        self.refinements = 0
        self.wavelength = params['wavelength']
        self.n_core = params['n_core']
        self.n_clad = params['n_clad']

    @property
    def wavelength(self):
        """Get wavelength."""
        return self._wavelength

    @wavelength.setter
    def wavelength(self, wl):
        """ Set wavelength and associated material parameters."""
        self._wavelength = wl
        self.k0 = 2 * np.pi / self._wavelength
        self.freq = self.v0 / self._wavelength
        self.omega = 2 * np.pi * self.freq

        try:
            self.k_core = self.k0 * self.n_core
        except AttributeError:
            pass
        try:
            self.k_clad = self.k0 * self.n_clad
        except AttributeError:
            pass

    @property
    def n_core(self):
        """Get N."""
        return self._n_core

    @n_core.setter
    def n_core(self, n):
        self._n_core = n
        self.e1 = n ** 2 * self.e0

        try:
            self.k_core = self.k0 * self._n_core
        except AttributeError:
            pass

    @property
    def n_clad(self):
        """Get N."""
        return self._n_clad

    @n_clad.setter
    def n_clad(self, n):
        self._n_clad = n
        self.e2 = n ** 2 * self.e0

        try:
            self.k_clad = self.k0 * self._n_clad
        except AttributeError:
            pass

    def create_mesh(self):
        """Set materials, max diameters and create mesh."""
        # Set the materials for the domain.

        self.geo.SetMaterial(1, 'core')
        self.geo.SetMaterial(2, 'clad')

        # Set the maximum mesh sizes in subdomains

        self.geo.SetDomainMaxH(1, self.core_maxh)
        self.geo.SetDomainMaxH(2, self.clad_maxh)

        mesh = ng.Mesh(self.geo.GenerateMesh())
        mesh.Curve(6)

        return mesh

    def reset_mesh(self):
        """Reset to original mesh."""
        self.geo = self.geometry(self.r_core, self.r_clad, self.scale)
        self.mesh = self.create_mesh()

    def geometry(self, r_core, r_clad, scale):
        """Make Geometry."""
        geo = geom2d.SplineGeometry()

        R_core = r_core / scale
        R_clad = r_clad / scale

        geo.AddCircle(c=(0, 0), r=R_core, leftdomain=1, rightdomain=2,
                      bc='core_cladding_interface')

        geo.AddCircle(c=(0, 0), r=R_clad, leftdomain=2,
                      bc='OuterCircle')

        return geo

    def refine(self, n=1):
        """Refine mesh by dividing each triangle into four."""
        self.refinements += n
        for i in range(n):
            self.mesh.ngmesh.Refine()
            self.mesh = ng.Mesh(self.mesh.ngmesh.Copy())
        self.mesh.Curve(6)

    def beta_from_Z(self, Z):
        """ Returns dimensional scaled physical propagation constants (β),
        given non-dimensional Z values: β = sqrt(L²k²n₀² - Z²) / L, where
        L is scale."""

        Z = np.array(Z, dtype=np.complex128)

        beta_s = (self.scale*self.k_clad)**2 - Z**2

        return np.sqrt(beta_s)

    def Z_from_beta(self, beta_s):
        """ Return non-dimensional Z, given dimensional scaled beta, ie,
        return Z = (L²k²n₀² - β²)^1/2. """

        beta_s = np.array(beta_s, dtype=np.complex128)

        Z2 = (self.scale * self.k_clad) ** 2 - beta_s ** 2

        return np.sqrt(Z2)

    def power(self, E, H, real_power=True, bent=False):
        """
        Find power of mode with electric and magnetic fiels E and H.
        If E and H are from different modes, this method finds dot product
        of the two modes according to the orthogonality type relationship
        found in Marcuse, Light Transmission Optics 2nd edition, eq 8.5.12 (and
        also in Snyder's Optical Waveguide Theory equation 11-13).

        Parameters
        ----------
        E : ngsolve coefficient function
            Electric of first mode organized as E = [Ex, Ey, Ez] (or
            [Er, Ephi, Ez] for bend modes)
        H : same type as E
            Magnetic field of second mode (organized in same way).
        bent : bool, optional
            Determines if mode is experiencing bending and changes vector
            corresponding to direction of propagation to correspond. The
            default is False.

        Returns
        -------
        p : float or complex
            Returns power if E and H belong to same mode.  Returns 'dot
            product type' value if E and H belong to distinct modes.

        """

        if bent:
            e = ng.CoefficientFunction((0, 1, 0))
        else:
            e = ng.CoefficientFunction((0, 0, 1))
        Sm = ng.Cross(E, ng.Conj(H))
        p = 1/2 * ng.Integrate(Sm * e, self.mesh)
        return p

# Hybrid Modes

    def hybrid_det(self, beta, nu, clad='h1'):
        """
        Return determinant of matching matrix for hybrid modes (both Ez and Hz
        components non-zero) for radial step index fiber.  Used to determine
        exact propagation constants for guided hybrid modes.

        Note that we assume beta to be non-dimensional for all computations,
        (so if we know the true beta we should supply beta * scale).

        Parameters
        ----------
        beta : float or complex
            Non-dimensional propagation constant at which to evaluate
            determinant.
        nu : int
            Integer corresponding to number of oscillations of mode in
            azimuthal direction.
        clad : str, optional
            Function to use in cladding.  If set to h1, Hankel1 is used. If
            set to h2, Hankel2 is used.  The latter is implemented to find
            leaky modes.

        Raises
        ------
        ValueError
            If nu is not an integer.  Also if nu is zero.  Nu being zero
            corresponds to transverse (TE or TM) modes, and is implemented
            in separate methods

        Returns
        -------
        complex
            Value of determinant of matching matrix at input beta.

        """
        if type(nu) is not int:
            raise ValueError('Only integer nu values allowed.')

        if nu == 0:
            raise ValueError('Use TE_det or TM_det for zero nu value.')

        beta = np.array(beta, dtype=np.complex128)

        a = self.r_core / self.scale
        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale

        G = np.sqrt(beta**2 - k2 ** 2)
        K = np.sqrt(k1**2 - beta ** 2)

        if clad == 'h1':
            A = a * (beta**2 - k2 ** 2) / K * jvp(nu, K * a) / jv(nu, K * a)
            B = 1j * a * G * h1vp(nu, 1j * G * a) / hankel1(nu, 1j * G * a)

            R = nu * (self.e1 / self.e2 - 1) * beta * k2 / (k1**2 - beta ** 2)

        elif clad == 'h2':
            A = a * (beta**2 - k2 ** 2) / K * jvp(nu, K * a) / jv(nu, K * a)
            B = 1j * a * G * h2vp(nu, 1j * G * a) / hankel2(nu, 1j * G * a)

            R = nu * (self.e1 / self.e2 - 1) * beta * k2 / (k1**2 - beta ** 2)
        else:
            raise ValueError('Cladding function must be h1 or h2.')

        return (self.e1 / self.e2 * A + B) * (A + B) - R ** 2

    def hybrid_coefficients(self, beta, nu, A=1, clad='h1'):
        """Coefficients for hybrid modes. Provided beta should be scaled."""

        if nu == 0:
            raise TypeError(
                "Only non-zero nu values allowed.  Use TE/TM version in \
                    other notebook for nu=0.")

        a = self.r_core / self.scale
        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale

        e1 = self.e1
        e2 = self.e2
        mu0 = self.mu0
        w = self.omega * self.scale

        G = np.sqrt(beta ** 2 - k2 ** 2)
        K = np.sqrt(k1 ** 2 - beta ** 2)

        Jvka = jv(nu, K * a)

        if clad == 'h1':
            outer = hankel1
            outer_p = h1vp
        elif clad == 'h2':
            outer = hankel2
            outer_p = h2vp

        H1iga = outer(nu, 1j * G * a)
        Jvpka = jvp(nu, K * a)
        H1piga = outer_p(nu, 1j * G * a)

        inner_num = a * K * G * (e1 * G * Jvpka * H1iga +
                                 1j * e2 * K * Jvka * H1piga)
        inner_denom = w * (e1 - e2) * mu0 * beta * Jvka * H1iga

        inner_factor = 1j / nu * (inner_num / inner_denom)
        B = A * inner_factor

        cross_factor = Jvka / H1iga
        C = cross_factor * A
        D = cross_factor * B

        return A, B, C, D

    def hybrid_fields(self, beta, nu, A=1, clad='h1'):
        """Find mode profile given non-dimensional beta and associated nu."""
        A, B, C, D = self.hybrid_coefficients(beta, nu, A, clad=clad)

        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale

        e1 = self.e1
        e2 = self.e2
        mu0 = self.mu0
        w = self.omega * self.scale

        G = np.sqrt(beta ** 2 - k2 ** 2)
        K = np.sqrt(k1 ** 2 - beta ** 2)

        F1 = -1j / (k1 ** 2 - beta ** 2)
        F2 = -1 / (beta ** 2 - k2 ** 2)

        JvKr = Jv(K * r, nu)
        JvpKr = Jvp(K * r, nu)
        JvppKr = Jvpp(K * r, nu)

        if clad == 'h1':
            outer = Hankel1
            outer_p = Hankel1p
            outer_pp = Hankel1pp
        elif clad == 'h2':
            outer = Hankel2
            outer_p = Hankel2p
            outer_pp = Hankel2pp
        else:
            raise ValueError('Cladding must be h1 or h2.')

        H1Gr = outer(1j * G * r, nu)
        H1pGr = outer_p(1j * G * r, nu)
        H1ppGr = outer_pp(1j * G * r, nu)

        einu = exp(1j * nu * theta)
        einum = exp(-1j * nu * theta)

        # Core
        Ez_core = A * JvKr * einu

        Er_core = F1 * (beta * K * A * JvpKr +
                        1j * w * mu0 * nu / r * B * JvKr) * einu

        Ephi_core = F1 * (1j * beta * nu / r * A * JvKr -
                          K * w * mu0 * B * JvpKr) * einu

        Hz_core = B * JvKr * einu

        Hr_core = F1 * (-1j * w * e1 * nu / r * A * JvKr +
                        K * beta * B * JvpKr) * einu

        Hphi_core = F1 * (K * w * e1 * A * JvpKr +
                          1j * beta * nu / r * B * JvKr) * einu

        # Cladding

        Ez_clad = C * H1Gr * einu

        Er_clad = F2 * (beta * G * C * H1pGr +
                        w * mu0 * nu / r * D * H1Gr) * einu

        Ephi_clad = F2 * (beta * nu / r * C * H1Gr -
                          G * w * mu0 * D * H1pGr) * einu

        Hz_clad = D * H1Gr * einu

        Hr_clad = F2 * (-w * e2 * nu / r * C * H1Gr +
                        G * beta * D * H1pGr) * einu

        Hphi_clad = F2 * (G * w * e2 * C * H1pGr +
                          beta * nu / r * D * H1Gr) * einu

        # Cartesian

        Ex_core = (x * Er_core - y * Ephi_core) / r
        Ey_core = (y * Er_core + x * Ephi_core) / r

        Ex_clad = (x * Er_clad - y * Ephi_clad) / r
        Ey_clad = (y * Er_clad + x * Ephi_clad) / r

        Hx_core = (x * Hr_core - y * Hphi_core) / r
        Hy_core = (y * Hr_core + x * Hphi_core) / r

        Hx_clad = (x * Hr_clad - y * Hphi_clad) / r
        Hy_clad = (y * Hr_clad + x * Hphi_clad) / r

        # Functions

        Hz = CoefficientFunction([Hz_core, Hz_clad])
        Ez = CoefficientFunction([Ez_core, Ez_clad])

        Er = CoefficientFunction([Er_core, Er_clad])
        Hr = CoefficientFunction([Hr_core, Hr_clad])

        Ephi = CoefficientFunction([Ephi_core, Ephi_clad])
        Hphi = CoefficientFunction([Hphi_core, Hphi_clad])

        Ex = CoefficientFunction([Ex_core, Ex_clad])
        Ey = CoefficientFunction([Ey_core, Ey_clad])

        Hx = CoefficientFunction([Hx_core, Hx_clad])
        Hy = CoefficientFunction([Hy_core, Hy_clad])

        # Fields

        Etv = CoefficientFunction((Ex, Ey))
        Htv = CoefficientFunction((Hx, Hy))

        # Gradients Core

        dEz_dr_core = A * K * JvpKr * einu

        dEr_dr_core = F1 * (beta * K**2 * A * JvppKr +
                            1j * w * mu0 * nu * B * (K * JvpKr/r -
                                                     JvKr/r**2)) * einu

        dEphi_dr_core = F1 * (1j * beta * nu * A * (K * JvpKr / r - JvKr/r**2)
                              - K**2 * w * mu0 * B * JvppKr) * einu

        dHz_dr_core = B * K * JvpKr * einu

        dHr_dr_core = F1 * (-1j * w * e1 * nu * A *
                            (K * JvpKr / r - JvKr/r**2) +
                            K**2 * beta * B * JvppKr) * einu

        dHphi_dr_core = F1 * (K**2 * w * e1 * A * JvppKr +
                              1j * beta * nu * B *
                              (K * JvpKr / r - JvKr/r**2)) * einu

        # Gradients Cladding

        dEz_dr_clad = C * 1j * G * H1pGr * einu

        dEr_dr_clad = F2 * (beta * 1j * G**2 * C * H1ppGr +
                            w * mu0 * nu * D *
                            (1j * G * H1pGr/r - H1Gr/r**2)) * einu

        dEphi_dr_clad = F2 * (beta * nu * C * (1j * G * H1pGr/r - H1Gr/r**2) -
                              G * w * mu0 * D * H1pGr) * einu

        dHz_dr_clad = D * 1j * G * H1pGr * einu

        dHr_dr_clad = F2 * (-w * e2 * nu * C * (1j * G * H1pGr/r - H1Gr/r**2) +
                            1j * G**2 * beta * D * H1ppGr) * einu

        dHphi_dr_clad = F2 * (1j * G**2 * w * e2 * C * H1ppGr +
                              beta * nu * D *
                              (1j * G * H1pGr/r - H1Gr/r**2)) * einu

        # Gradients Functions

        dHz_dr = CoefficientFunction([dHz_dr_core, dHz_dr_clad])
        dEz_dr = CoefficientFunction([dEz_dr_core, dEz_dr_clad])

        dEr_dr = CoefficientFunction([dEr_dr_core, dEr_dr_clad])
        dHr_dr = CoefficientFunction([dHr_dr_core, dHr_dr_clad])

        dEphi_dr = CoefficientFunction([dEphi_dr_core, dEphi_dr_clad])
        dHphi_dr = CoefficientFunction([dHphi_dr_core, dHphi_dr_clad])

        # Cartesian Gradient Functions

        dHz_dx = dHz_dr * x/r - y/r**2 * (1j * nu * Hz)
        dHz_dy = dHz_dr * y/r + x/r**2 * (1j * nu * Hz)

        dEz_dx = dEz_dr * x/r - y/r**2 * (1j * nu * Ez)
        dEz_dy = dEz_dr * y/r + x/r**2 * (1j * nu * Ez)

        dHr_dx = dHr_dr * x/r - y/r**2 * (1j * nu * Hr)
        dHr_dy = dHr_dr * y/r + x/r**2 * (1j * nu * Hr)

        dEr_dx = dEr_dr * x/r - y/r**2 * (1j * nu * Er)
        dEr_dy = dEr_dr * y/r + x/r**2 * (1j * nu * Er)

        dHphi_dx = dHphi_dr * x/r - y/r**2 * (1j * nu * Hphi)
        dHphi_dy = dHphi_dr * y/r + x/r**2 * (1j * nu * Hphi)

        dEphi_dx = dEphi_dr * x/r - y/r**2 * (1j * nu * Ephi)
        dEphi_dy = dEphi_dr * y/r + x/r**2 * (1j * nu * Ephi)

        # Gradient Fields

        grad_Hz = CoefficientFunction((dHz_dx, dHz_dy))
        grad_Ez = CoefficientFunction((dEz_dx, dEz_dy))

        grad_Hr = CoefficientFunction((dHr_dx, dHr_dy))
        grad_Er = CoefficientFunction((dEr_dx, dEr_dy))

        grad_Hphi = CoefficientFunction((dHphi_dx, dHphi_dy))
        grad_Ephi = CoefficientFunction((dEphi_dx, dEphi_dy))

        return {'Ez': Ez, 'Hz': Hz, 'Etv': Etv, 'Htv': Htv,
                'Er': Er, 'Hr': Hr, 'Ephi': Ephi, 'Hphi': Hphi,
                'Ex': Ex, 'Ey': Ey, 'Hx': Hx, 'Hy': Hy, 'exp_inv': einum,
                'dHz_dr': dHz_dr, 'dEz_dr': dEz_dr, 'dHr_dr': dHr_dr,
                'dEr_dr': dEr_dr, 'dHphi_dr': dHphi_dr, 'dEphi_dr': dEphi_dr,
                'grad_Hz': grad_Hz, 'grad_Ez': grad_Ez, 'grad_Hr': grad_Hr,
                'grad_Er': grad_Er, 'grad_Hphi': grad_Hphi,
                'grad_Ephi': grad_Ephi
                }

    #  Transverse Modes

    def TE_det(self, beta, clad='h1'):
        beta = np.array(beta, dtype=np.complex128)

        a = self.r_core / self.scale
        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale

        G = np.sqrt(beta**2 - k2 ** 2)
        K = np.sqrt(k1**2 - beta ** 2)

        if clad == 'h1':
            val = G / K * jv(1, K * a) / jv(0, K * a) \
                + 1j * hankel1(1, 1j * G * a) / hankel1(0, 1j * G * a)
        elif clad == 'h2':
            val = G / K * jv(1, K * a) / jv(0, K * a) \
                + 1j * hankel2(1, 1j * G * a) / hankel2(0, 1j * G * a)
        else:
            raise ValueError('Cladding must be h1 or h2.')
        return val

    def TM_det(self, beta, clad='h1'):
        beta = np.array(beta, dtype=np.complex128)

        a = self.r_core / self.scale
        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale

        G = np.sqrt(beta**2 - k2 ** 2)
        K = np.sqrt(k1**2 - beta ** 2)

        if clad == 'h1':
            val = (self.n_core / self.n_clad) ** 2 * G / K * \
                jv(1, K * a) / jv(0, K * a) \
                + 1j * hankel1(1, 1j * G * a) / hankel1(0, 1j * G * a)
        elif clad == 'h2':
            val = (self.n_core / self.n_clad) ** 2 * G / K * \
                jv(1, K * a) / jv(0, K * a) \
                + 1j * hankel2(1, 1j * G * a) / hankel2(0, 1j * G * a)
        else:
            raise ValueError('Cladding must be h1 or h2.')
        return val

    def TE_fields(self, beta, B=1, clad='h1'):
        a = self.r_core / self.scale
        k1 = self.k_core * self.scale
        k2 = self.k_clad * self.scale
        k0 = self.k0 * self.scale

        G = np.sqrt(beta**2 - k2 ** 2)
        K = np.sqrt(k1**2 - beta ** 2)

        if clad == 'h1':
            outer = Hankel1
            D = jv(0, K * a) / hankel1(0, 1j * G * a) * B
        elif clad == 'h2':
            outer = Hankel2
            D = jv(0, K * a) / hankel2(0, 1j * G * a) * B

        Hz_core = B * Jv(K * r, 0)
        Hz_clad = D * outer(1j * G * r, 0)
        Hz = CoefficientFunction([Hz_core, Hz_clad])

        Ephi_core = - 1j / K * k0 * B * Jv(K * r, 1)
        Ephi_clad = - 1 / G * k0 * D * outer(1j * G * r, 1)
        Ephi = CoefficientFunction([Ephi_core, Ephi_clad])

        Hr_core = 1j / K * beta * B * Jv(K * r, 1)
        Hr_clad = 1 / G * beta * D * outer(1j * G * r, 1)
        Hr = CoefficientFunction([Hr_core, Hr_clad])

        Ex_core, Ex_clad = -y * Ephi_core / r, -y * Ephi_clad / r
        Ex = CoefficientFunction([Ex_core, Ex_clad])

        Ey_core, Ey_clad = x * Ephi_core / r,  x * Ephi_clad / r
        Ey = CoefficientFunction([Ey_core, Ey_clad])

        Etv = CoefficientFunction((Ex, Ey))

        Hx_core, Hx_clad = x * Hr_core / r, x * Hr_clad / r
        Hx = CoefficientFunction([Hx_core, Hx_clad])

        Hy_core, Hy_clad = y * Hr_core / r, y * Hr_clad / r
        Hy = CoefficientFunction([Hy_core, Hy_clad])

        Htv = CoefficientFunction((Hx, Hy))

        return {'Hz': Hz, 'Etv': Etv, 'Htv': Htv, 'Ex': Ex, 'Ey': Ey,
                'Hx': Hx, 'Hy': Hy, 'Ephi': Ephi, 'Hr': Hr}
