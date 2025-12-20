#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 16 14:21:37 2022

@author: pv

"""
import ngsolve as ng
from pyeigfeast.spectralproj.ngs import NGvecs, SpectralProjNGGeneral
from pyeigfeast.spectralproj import SpectralProjNGPolyGeneral
from pyeigfeast import SpectralProjNGR


class Vector_Mode():
    """Class containing vectorial modefinding functions."""

    def __init__(self):
        super(Vector_Mode, self).__init__()

    def E_field(self, p, center, radius, alpha=0, alpha_vert=None,
                pml_type=None, npts=4, nspan=5, niterations=10,
                use_P=False, use_Ys=False, set_P=False, set_Ys=False,
                eps_tv=None, eps_z=None, rhoinv=0.0, stop_tol=1e-13,
                quadrule='circ_trapez_shift', seed=1, set_betas=False,
                n_restarts=0, interface_materials='core',
                dirichlet='', **feastkwargs):
        """
        Find modes of unbent fiber using the electric field.

        This method seeks propagation constants for unbent modes in the complex
        plane inside a contour with user provided 'center' and 'radius'.  Mode
        profiles are approximated with elements of order 'p'.  PML can be set
        to be 'radial' or 'square', and PML strength is set using 'alpha' (and
        'alpha_vert').

        Boundary conditions can be set to zero using the keyword argument
        'dirichlet', otherwise no specified behavior exists on the boundary
        (and the default ngsolve behavior has been over-ridden).

        This method computes inverses of matrices along the contour to form
        a spectral projector object P.  This object can be stored as an
        attribute and reused using the keyword arguments 'set_P' and 'use_P'.
        One can also store a set of vectors and reuse them using the 'set_Ys'
        and 'use_Ys' arguments.  Note that since the projector depends on the
        center and radius, one must reform the projector if changing the search
        contour.

        Note on PML alpha values: the PML is implemented with real variables
        and real functions, no imaginary components are used.  Thus, to
        introduce the complex change of variables, one must use imaginary
        values for alpha.  In particular for seeking leaky modes, alpha should
        be pure imaginary (and above the real axis).  For evanescent modes
        pure real alpha would be appropriate (and likely negative).

        Parameters
        ----------
        p : int
            Order of elements for estimating the mode profile.

        center : complex
            Center of contour in complex plane.

        radius : float
            Radius of contour in complex plane.

        alpha : complex, optional
            Strength of pml. If alpha_vert is not given, this alpha is used
            for the pml parameter in both the horizontal and vertical
            directions.  If alpha_vert is given, this alpha is used only for
            the pml in the horizontal direction.  Note that for radial pml,
            this alpha is used exclusively.  The default is 0 (pml turned off).

        alpha_vert : complex, optional
            Strength of pml in the vertical direction. Used only for square
            pml.  The default is None.

        pml_type : str, optional
            String describing shape of pml. Allowed values are 'square' and
            'radial'. If not provided, current pml_type for mesh is used.
            The default is None.

        npts : int, optional
            Number of contour points. The default is 4.

        nspan : int, optional
            Number of vectors being sought. The default is 5.

        niterations : int, optional
            Number of iterations for feast. The default is 10.

        use_P : bool, optional
            Use stored spectral projector. The default is False.

        use_Ys : bool, optional
            Use stored vectors (both left and right). The default is False.

        set_P : bool, optional
            Set currently created projector as attribute. Overwrites previously
            stored projector. The default is False.

        set_Ys : TYPE, optional
            Set vectors found by feast as attribute. Overwrites previously
            stored vectors. The default is False.

        eps_tv : coefficient function, optional
            Transverse permittivity matrix. This should be a 2x2 matrix given
            as a ngsolve coefficient function, which can be created by:

                eps_tv = ng.CoefficientFunction((a,b,c,d), dims=(2,2)).

            If not given, method assumes it to be diagonal and isotropic with
            entries all equal to epsilon_r = n**2.  The default is None.

        eps_z : coefficient function, optional
            Longitudinal permittivity. If not given, method assumes it to be
            equal to relative permittivity given from refractive index function
            n, ie eps_z = n**2.  The default is None.

        rhoinv : float, optional
            Float between zero and one for creation of elliptical contour. If
            the number is close to one the ellipse is very narrow, if close to
            zero the ellipse is nearly circular. The default is 0.0.

        stop_tol : float, optional
            Tolerance for terminating feast iterations. The default is 1e-13.

        quadrule : str, optional
            Quadrature rule for contour. If using ellipses, one should set this
            to be 'ellipse_trapez_shift'.  By default we use circular contours
            so the default is 'circ_trapez_shift'.

        seed : int, optional
            Seed for generation of random starting vectors. The default is 1.

        set_betas : bool, optional
            Set found betas as attribute. The default is False.

        n_restarts : int, optional
            Number of times to restart feast algorithm if it does not converge
            within provided number of iterations. The default is 0.

        interface_materials : str, optional
            String detailing which materials in the geometry have interfaces
            between them on which we need to perform a jump integral.
            This will typically consist of those materials for which the
            refractive index is not equal to the index of the material which
            touches the boundary of the geometry, though may exclude materials
            serving purely computation purposes (such as the 'computational
            core' material in some PBG fibers).

            For a geometry with a core material labeled 'core', a cladding
            material labeled 'clad', a polymer material labeled 'poly', and
            a pml region with material labeled 'outer,' one would provide the
            string

                interface_materials = 'core|clad|poly'.

            The default is 'core'.

        dirichlet : str, optional
            String giving computational boundaries on which to set Dirichlet
            conditions. Note that this only places those conditions on the
            z-component of the field.  The default is ''.

        **feastkwargs : keyword arguments
            Further arguments for the feast algorithm.

        Returns
        -------
        betas : list
            List of complex estimates of propagation constants.
        y : span
            Estimated mode profiles.
        yl : span
            Estimated mode profiles (from left eigenvectors).
        hist : dict
            Dictionary of relevant convergence data from feast.

        """
        if not use_P:
            # Set PML functions
            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert)

            curl_pml = pml_functions['curl_pml']
            grad_pml, det = pml_functions['grad_pml'], pml_functions['det']
            J = pml_functions['J']

            n = ng.specialcf.normal(2)
            t = ng.specialcf.tangential(2)

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            # For jump integrals over interfaces
            dr = ng.ds(definedon=self.mesh.Materials(interface_materials),
                       skeleton=1)

            ds = ng.ds(definedon=self.mesh.Boundaries(
                'OuterCircle'), skeleton=1)

            k0 = self.k0 * self.scale
            eps_r = self.N ** 2

            if eps_tv is None:
                eps_tv = ng.CoefficientFunction((eps_r, 0, 0, eps_r),
                                                dims=(2, 2))
            if eps_z is None:
                eps_z = eps_r

            Ez = ng.H1(self.mesh, order=p, dirichlet='OuterCircle',
                       complex=True, dgjumps=True)
            Etv = ng.HCurl(self.mesh, order=p, type1=True,
                           dirichlet='OuterCircle',
                           dgjumps=True, complex=True)

            E_fes = ng.FESpace([Etv, Ez])
            E_all, V_all = E_fes.TnT()

            E, e = E_all[:]
            V, v = V_all[:]

            A0 = ng.BilinearForm(E_fes, check_unused=False)
            A0 += -ng.curl(E) * ng.curl(V) * dx_int
            A0 += k0 ** 2 * eps_tv * E * V * dx_int
            A0 += -ng.grad(e) * ng.grad(v) * dx_int
            A0 += k0 ** 2 * eps_z * e * v * dx_int

            A0 += -curl_pml(E) * curl_pml(V) * det * dx_pml
            A0 += k0 ** 2 * eps_tv * E * V * det * dx_pml
            A0 += -grad_pml(e) * grad_pml(v) * det * dx_pml
            A0 += k0 ** 2 * eps_z * e * v * det * dx_pml

            # Jump terms for A0
            # First term below is not necessary: curlE=Hz is continuous
            # A0 += (ng.curl(E.Other()) - ng.curl(E)) * V * t * dr
            A0 += v * (ng.grad(e.Other()) - ng.grad(e)) * n * dr

            # Boundary terms for A0
            A0 += curl_pml(E) * V.Trace() * (J * t) * ds
            A0 += v * grad_pml(e, boundary=True) * (J * n) * ds

            A1 = ng.BilinearForm(E_fes, check_unused=False)
            A1 += 1j * ng.grad(e) * V * dx_int
            A1 += -1j * E * ng.grad(v) * dx_int

            A1 += 1j * grad_pml(e) * V * det * dx_pml
            A1 += -1j * E * grad_pml(v) * det * dx_pml

            # Jump terms for A1
            A1 += 1j * v * (E.Other() - E) * n * dr
            # Boundary terms for A0
            A1 += 1j * v * E.Trace() * (J * n) * ds

            A2 = ng.BilinearForm(E_fes, check_unused=False)
            A2 += - E * V * dx_int
            A2 += - E * V * det * dx_pml

            AA = [A0, A1, A2]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGPolyGeneral(AA, E_fes, radius=radius,
                                          center=center,
                                          npts=npts, rhoinv=rhoinv,
                                          quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            E2 = ng.FESpace([E_fes, E_fes])
            Y = NGvecs(E2, nspan)
            Yl = Y.create()
            Y.setrandom(seed=seed)
            Yl.setrandom(seed=seed)
        else:
            print('Using stored vectors.\n')
            Y = self.Y
            Yl = self.Yl

        betas, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                                     nrestarts=n_restarts, stop_tol=stop_tol,
                                     niterations=niterations, **feastkwargs)

        y = P.first(Y)
        yl = P.first(Yl)

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, y, yl, hist

    def E_field_bent(self, R_bend, p, center, radius, alpha=0, alpha_vert=None,
                     pml_type=None, npts=4, nspan=5, niterations=10,
                     use_P=False, use_Ys=False, set_P=False, set_Ys=False,
                     eps_tv=None, eps_phi=None, rhoinv=0.0, stop_tol=1e-13,
                     quadrule='circ_trapez_shift', seed=1, set_betas=False,
                     n_restarts=0, interface_materials='core', **feastkwargs):
        """
        Find modes of bent fiber (with radius R_bend) using the electric field.

        This method seeks propagation constants for bent modes in the complex
        plane inside a contour with user provided 'center' and 'radius'.  Mode
        profiles are approximated with elements of order 'p'.  PML can be set
        to be 'radial' or 'square', and PML strength is set using 'alpha' (and
        'alpha_vert').

        Boundary conditions can be set to zero using the keyword argument
        'dirichlet', otherwise no specified behavior exists on the boundary
        (and the default ngsolve behavior has been over-ridden).

        This method computes inverses of matrices along the contour to form
        a spectral projector object P.  This object can be stored as an
        attribute and reused using the keyword arguments 'set_P' and 'use_P'.
        One can also store a set of vectors and reuse them using the 'set_Ys'
        and 'use_Ys' arguments.  Note that since the projector depends on the
        center and radius, one must reform the projector if changing the search
        contour.

        Note on PML alpha values: the PML is implemented with real variables
        and real functions, no imaginary components are used.  Thus, to
        introduce the complex change of variables, one must use imaginary
        values for alpha.  In particular for seeking leaky modes, alpha should
        be pure imaginary (and above the real axis).  For evanescent modes
        pure real alpha would be appropriate (and likely negative).

        Parameters
        ----------

        R_bend : float
            Non-Dimensional bend radius.

        p : int
            Order of elements for estimating the mode profile.

        center : complex
            Center of contour in complex plane.

        radius : float
            Radius of contour in complex plane.

        alpha : complex, optional
            Strength of pml. If alpha_vert is not given, this alpha is used
            for the pml parameter in both the horizontal and vertical
            directions.  If alpha_vert is given, this alpha is used only for
            the pml in the horizontal direction.  Note that for radial pml,
            this alpha is used exclusively.  The default is 0 (pml turned off).

        alpha_vert : complex, optional
            Strength of pml in the vertical direction. Used only for square
            pml.  The default is None.

        pml_type : str, optional
            String describing shape of pml. Allowed values are 'square' and
            'radial'. If not provided, current pml_type for mesh is used.
            The default is None.

        npts : int, optional
            Number of contour points. The default is 4.

        nspan : int, optional
            Number of vectors being sought. The default is 5.

        niterations : int, optional
            Number of iterations for feast. The default is 10.

        use_P : bool, optional
            Use stored spectral projector. The default is False.

        use_Ys : bool, optional
            Use stored vectors (both left and right). The default is False.

        set_P : bool, optional
            Set currently created projector as attribute. Overwrites previously
            stored projector. The default is False.

        set_Ys : TYPE, optional
            Set vectors found by feast as attribute. Overwrites previously
            stored vectors. The default is False.

        eps_tv : coefficient function, optional
            Transverse permittivity matrix. This should be a 2x2 matrix given
            as a ngsolve coefficient function, which can be created by:

                eps_tv = ng.CoefficientFunction((a,b,c,d), dims=(2,2)).

            If not given, method assumes it to be diagonal and isotropic with
            entries all equal to epsilon_r = n**2.  The default is None.

        eps_phi : coefficient function, optional
            Longitudinal permittivity. If not given, method assumes it to be
            equal to relative permittivity given from refractive index function
            n, ie eps_z = n**2.  The default is None.

        rhoinv : float, optional
            Float between zero and one for creation of elliptical contour. If
            the number is close to one the ellipse is very narrow, if close to
            zero the ellipse is nearly circular. The default is 0.0.

        stop_tol : float, optional
            Tolerance for terminating feast iterations. The default is 1e-13.

        quadrule : str, optional
            Quadrature rule for contour. If using ellipses, one should set this
            to be 'ellipse_trapez_shift'.  By default we use circular contours
            so the default is 'circ_trapez_shift'.

        seed : int, optional
            Seed for generation of random starting vectors. The default is 1.

        set_betas : bool, optional
            Set found betas as attribute. The default is False.

        n_restarts : int, optional
            Number of times to restart feast algorithm if it does not converge
            within provided number of iterations. The default is 0.

        interface_materials : str, optional
            String detailing which materials in the geometry have interfaces
            between them on which we need to perform a jump integral.
            This will typically consist of those materials for which the
            refractive index is not equal to the index of the material which
            touches the boundary of the geometry, though may exclude materials
            serving purely computation purposes (such as the 'computational
            core' material in some PBG fibers).

            For a geometry with a core material labeled 'core', a cladding
            material labeled 'clad', a polymer material labeled 'poly', and
            a pml region with material labeled 'outer,' one would provide the
            string

                interface_materials = 'core|clad|poly'.

            The default is 'core'.

        dirichlet : str, optional
            String giving computational boundaries on which to set Dirichlet
            conditions. Note that this only places those conditions on the
            z-component of the field.  The default is ''.

        **feastkwargs : keyword arguments
            Further arguments for the feast algorithm.

        Returns
        -------
        betas : list
            List of complex estimates of propagation constants.
        y : span
            Estimated mode profiles.
        yl : span
            Estimated mode profiles (from left eigenvectors).
        hist : dict
            Dictionary of relevant convergence data from feast.

        """

        if not use_P:

            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert,
                                                   R_bend)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert, R_bend)

            rh = ng.x + R_bend
            curl_pml = pml_functions['curl_pml']
            grad_pml, det = pml_functions['grad_pml'], pml_functions['det']
            J, J_inv_T = pml_functions['J'], pml_functions['J_inv_T']
            r_pml = pml_functions['x_pml']

            n = ng.specialcf.normal(2)
            t = ng.specialcf.tangential(2)

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            # For jump integrals over interfaces
            dr = ng.ds(definedon=self.mesh.Materials(interface_materials),
                       skeleton=1)

            ds = ng.ds(definedon=self.mesh.Boundaries(
                'OuterCircle'), skeleton=1)

            k0 = self.k0 * self.scale
            eps_r = self.N ** 2
            if eps_tv is None:
                eps_tv = ng.CoefficientFunction((eps_r, 0, 0, eps_r),
                                                dims=(2, 2))
            if eps_phi is None:
                eps_phi = eps_r

            Ez = ng.H1(self.mesh, order=p, complex=True, dgjumps=True)
            Etv = ng.HCurl(self.mesh, order=p, type1=True,
                           dgjumps=True, complex=True)

            E_fes = ng.FESpace([Etv, Ez])
            E_all, V_all = E_fes.TnT()
            E, e = E_all[:]
            W, w = V_all[:]

            grad_r = ng.CoefficientFunction((1, 0))
            grad_r_pml = J_inv_T * grad_r

            grad_re = rh * ng.grad(e) + e * grad_r
            grad_re_pml = r_pml * grad_pml(e) + e * grad_r_pml

            grad_re_bdry = r_pml * grad_pml(e, boundary=True) + \
                e.Trace() * grad_r_pml
            grad_re_Other = rh * ng.grad(e.Other()) + e * grad_r

            A0 = ng.BilinearForm(E_fes, check_unused=False)
            A0 += -rh * ng.curl(E) * ng.curl(W) * dx_int
            A0 += k0 ** 2 * rh * eps_tv * E * W * dx_int
            A0 += -1 / rh * grad_re * ng.grad(w) * dx_int
            A0 += k0 ** 2 * eps_phi * e * w * dx_int

            A0 += -r_pml * curl_pml(E) * curl_pml(W) * det * dx_pml
            A0 += k0 ** 2 * r_pml * eps_tv * E * W * det * dx_pml
            A0 += -1 / r_pml * grad_re_pml * grad_pml(w) * det * dx_pml
            A0 += k0 ** 2 * eps_phi * e * w * det * dx_pml

            # Jump terms for A0
            # Once again, curlE term is continuous since curlE = Hphi here
            # A0 += rh * (ng.curl(E.Other()) - ng.curl(E)) * W * t * dr
            A0 += w / rh * (grad_re_Other - grad_re) * n * dr

            # Boundary terms for A0
            A0 += r_pml * curl_pml(E) * W.Trace() * (J * t) * ds
            A0 += w / r_pml * grad_re_bdry * (J * n) * ds

            A1 = ng.BilinearForm(E_fes, check_unused=False)
            A1 += R_bend * 1j / rh * grad_re * W * dx_int
            A1 += -R_bend * 1j / rh * E * ng.grad(w) * dx_int

            A1 += R_bend * 1j / r_pml * grad_re_pml * W * det * dx_pml
            A1 += -R_bend * 1j / r_pml * E * grad_pml(w) * det * dx_pml

            # Jump terms for A1
            A1 += R_bend * 1j * w / rh * (E.Other() - E) * n * dr

            # Boundary terms for A1
            A1 += R_bend * 1j * w / r_pml * E.Trace() * (J * n) * ds

            A2 = ng.BilinearForm(E_fes, check_unused=False)
            A2 += -R_bend ** 2 / rh * E * W * dx_int
            A2 += -R_bend ** 2 / r_pml * E * W * det * dx_pml

            AA = [A0, A1, A2]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGPolyGeneral(AA, E_fes, radius=radius,
                                          center=center,
                                          npts=npts, rhoinv=rhoinv,
                                          quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            E2 = ng.FESpace([E_fes, E_fes])
            Y = NGvecs(E2, nspan)
            Yl = Y.create()
            Y.setrandom(seed=seed)
            Yl.setrandom(seed=seed)
        else:
            print('Using stored vectors.\n')
            Y = self.Y
            Yl = self.Yl

        betas, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                                     nrestarts=n_restarts, stop_tol=stop_tol,
                                     niterations=niterations, **feastkwargs)

        y = P.first(Y)
        yl = P.first(Yl)

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, y, yl, hist

    def full_field(self, p, center, radius, alpha=0, alpha_vert=None,
                   pml_type=None, npts=4, nspan=5, niterations=10,
                   use_P=False, use_Ys=False, set_P=False, set_Ys=False,
                   eps_tv=None, eps_z=None, rhoinv=0.0, stop_tol=1e-13,
                   quadrule='circ_trapez_shift', seed=1, set_betas=False,
                   n_restarts=0, guided=True, dirichlet='', **feastkwargs):
        """
        Find modes of unbent fiber using the full field.

        This method seeks propagation constants for unbent modes in the complex
        plane inside a contour with user provided 'center' and 'radius'.  Mode
        profiles are approximated with elements of order 'p'.  PML can be set
        to be 'radial' or 'square', and PML strength is set using 'alpha' (and
        'alpha_vert').

        Boundary conditions can be set to zero using the keyword argument
        'dirichlet', otherwise no specified behavior exists on the boundary
        (and the default ngsolve behavior has been over-ridden).

        This method computes inverses of matrices along the contour to form
        a spectral projector object P.  This object can be stored as an
        attribute and reused using the keyword arguments 'set_P' and 'use_P'.
        One can also store a set of vectors and reuse them using the 'set_Ys'
        and 'use_Ys' arguments.  Note that since the projector depends on the
        center and radius, one must reform the projector if changing the search
        contour.

        Note on PML alpha values: the PML is implemented with real variables
        and real functions, no imaginary components are used.  Thus, to
        introduce the complex change of variables, one must use imaginary
        values for alpha.  In particular for seeking leaky modes, alpha should
        be pure imaginary (and above the real axis).  For evanescent modes
        pure real alpha would be appropriate (and likely negative).

        Parameters
        ----------
        p : int
            Order of elements for estimating the mode profile.

        center : complex
            Center of contour in complex plane.

        radius : float
            Radius of contour in complex plane.

        alpha : complex, optional
            Strength of pml. If alpha_vert is not given, this alpha is used
            for the pml parameter in both the horizontal and vertical
            directions.  If alpha_vert is given, this alpha is used only for
            the pml in the horizontal direction.  Note that for radial pml,
            this alpha is used exclusively.  The default is 0 (pml turned off).

        alpha_vert : complex, optional
            Strength of pml in the vertical direction. Used only for square
            pml.  The default is None.

        pml_type : str, optional
            String describing shape of pml. Allowed values are 'square' and
            'radial'. If not provided, current pml_type for mesh is used.
            The default is None.

        npts : int, optional
            Number of contour points. The default is 4.

        nspan : int, optional
            Number of vectors being sought. The default is 5.

        niterations : int, optional
            Number of iterations for feast. The default is 10.

        use_P : bool, optional
            Use stored spectral projector. The default is False.

        use_Ys : bool, optional
            Use stored vectors (both left and right). The default is False.

        set_P : bool, optional
            Set currently created projector as attribute. Overwrites previously
            stored projector. The default is False.

        set_Ys : TYPE, optional
            Set vectors found by feast as attribute. Overwrites previously
            stored vectors. The default is False.

        eps_tv : coefficient function, optional
            Transverse permittivity matrix. This should be a 2x2 matrix given
            as a ngsolve coefficient function, which can be created by:

                eps_tv = ng.CoefficientFunction((a,b,c,d), dims=(2,2)).

            If not given, method assumes it to be diagonal and isotropic with
            entries all equal to epsilon_r = n**2.  The default is None.

        eps_z : coefficient function, optional
            Longitudinal permittivity. If not given, method assumes it to be
            equal to relative permittivity given from refractive index function
            n, ie eps_z = n**2.  The default is None.

        rhoinv : float, optional
            Float between zero and one for creation of elliptical contour. If
            the number is close to one the ellipse is very narrow, if close to
            zero the ellipse is nearly circular. The default is 0.0.

        stop_tol : float, optional
            Tolerance for terminating feast iterations. The default is 1e-13.

        quadrule : str, optional
            Quadrature rule for contour. If using ellipses, one should set this
            to be 'ellipse_trapez_shift'.  By default we use circular contours
            so the default is 'circ_trapez_shift'.

        seed : int, optional
            Seed for generation of random starting vectors. The default is 1.

        set_betas : bool, optional
            Set found betas as attribute. The default is False.

        n_restarts : int, optional
            Number of times to restart feast algorithm if it does not converge
            within provided number of iterations. The default is 0.

        guided: bool, optional
            Determines if we seek guided or leaky modes.  If we seek guided
            modes, type1 keyword is set to false for transverse electric field
            and set to true if we seek leaky modes. This seems to be necessary,
            but uncertain as to why.

        dirichlet : str, optional
            String giving computational boundaries on which to set Dirichlet
            conditions. Note that this only places those conditions on the
            z-component of the field.  The default is ''.

        **feastkwargs : keyword arguments
            Further arguments for the feast algorithm.

        Returns
        -------
        betas : list
            List of complex estimates of propagation constants.
        y : span
            Estimated mode profiles.
        yl : span
            Estimated mode profiles (from left eigenvectors).
        hist : dict
            Dictionary of relevant convergence data from feast.

        """
        if not use_P:
            # Set PML functions
            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert)

            curl_pml = pml_functions['curl_pml']
            det = pml_functions['det']
            J = pml_functions['J']

            t = ng.specialcf.tangential(2)

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            ds = ng.ds(definedon=self.mesh.Boundaries('OuterCircle'))

            k0 = self.k0 * self.scale
            eps_r = self.N ** 2

            if eps_tv is None:
                eps_tv = ng.CoefficientFunction((eps_r, 0, 0, eps_r),
                                                dims=(2, 2))
            if eps_z is None:
                eps_z = eps_r

            TVE = ng.HCurl(self.mesh, order=p, type1=not guided, complex=True)
            TVH = ng.VectorH1(self.mesh, order=p, complex=True)
            Z = ng.H1(self.mesh, order=p, dirichlet=dirichlet, complex=True)

            EH = ng.FESpace([TVE, Z, TVH, Z])

            E, e, H, h = EH.TrialFunction()

            D, d, G, g = EH.TestFunction()

            Hx, Hy = H[:]
            Gx, Gy = G[:]

            Ex, Ey = E[:]
            Dx, Dy = D[:]

            A0 = ng.BilinearForm(EH, check_unused=False)

            A0 += (e * self.curl(G, space='vech1') - k0 * H * G) * dx_int
            A0 += (g * ng.curl(E) - k0 * h * g) * dx_int
            A0 += (h * ng.curl(D) - k0 * eps_tv * E * D) * dx_int
            A0 += (d * self.curl(H, space='vech1') -
                   k0 * eps_z * e * d) * dx_int

            A0 += (e * curl_pml(G, space='vech1') - k0 * H * G) * det * dx_pml
            A0 += (g * curl_pml(E, space='hcurl') - k0 * h * g) * det * dx_pml
            A0 += (h * curl_pml(D, space='hcurl') -
                   k0 * eps_tv * E * D) * det * dx_pml
            A0 += (d * curl_pml(H, space='vech1') -
                   k0 * eps_z * e * d) * det * dx_pml

            A0 += - e * G * (J * t) * ds
            A0 += - h * D.Trace() * (J * t) * ds

            A1 = ng.BilinearForm(EH, check_unused=False)

            A1 += -1j * (Ey * Gx - Ex * Gy) * dx_int
            A1 += -1j * (Hy * Dx - Hx * Dy) * dx_int

            A1 += -1j * (Ey * Gx - Ex * Gy) * det * dx_pml
            A1 += -1j * (Hy * Dx - Hx * Dy) * det * dx_pml

            AA = [A0, A1]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGGeneral(EH, A0.mat, A1.mat, radius=radius,
                                      center=center,
                                      npts=npts, rhoinv=rhoinv,
                                      quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            Y = NGvecs(EH, nspan)
            Yl = Y.create()
            Y.setrandom(seed=seed)
            Yl.setrandom(seed=seed)
        else:
            print('Using stored vectors.\n')
            Y = self.Y
            Yl = self.Yl

        betas, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                                     nrestarts=n_restarts, stop_tol=stop_tol,
                                     niterations=niterations, **feastkwargs)

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, Y, Yl, hist

    def full_field_bent(self, R_bend, p, center, radius, alpha=0,
                        alpha_vert=None, pml_type=None, npts=4, nspan=5,
                        niterations=10, use_P=False, use_Ys=False, set_P=False,
                        set_Ys=False, eps_tv=None, eps_phi=None,
                        rhoinv=0.0, stop_tol=1e-13,
                        quadrule='circ_trapez_shift', seed=1,
                        set_betas=False,  n_restarts=0, guided=True,
                        **feastkwargs):
        """
        Find modes of bent fiber (with radius R_bend) using the full field.

        This method seeks propagation constants for bent modes in the complex
        plane inside a contour with user provided 'center' and 'radius'.  Mode
        profiles are approximated with elements of order 'p'.  PML can be set
        to be 'radial' or 'square', and PML strength is set using 'alpha' (and
        'alpha_vert').

        Boundary conditions can be set to zero using the keyword argument
        'dirichlet', otherwise no specified behavior exists on the boundary
        (and the default ngsolve behavior has been over-ridden).

        This method computes inverses of matrices along the contour to form
        a spectral projector object P.  This object can be stored as an
        attribute and reused using the keyword arguments 'set_P' and 'use_P'.
        One can also store a set of vectors and reuse them using the 'set_Ys'
        and 'use_Ys' arguments.  Note that since the projector depends on the
        center and radius, one must reform the projector if changing the search
        contour.

        Note on PML alpha values: the PML is implemented with real variables
        and real functions, no imaginary components are used.  Thus, to
        introduce the complex change of variables, one must use imaginary
        values for alpha.  In particular for seeking leaky modes, alpha should
        be pure imaginary (and above the real axis).  For evanescent modes
        pure real alpha would be appropriate (and likely negative).

        Parameters
        ----------

        R_bend : float
            Non-Dimensional bend radius.

        p : int
            Order of elements for estimating the mode profile.

        center : complex
            Center of contour in complex plane.

        radius : float
            Radius of contour in complex plane.

        alpha : complex, optional
            Strength of pml. If alpha_vert is not given, this alpha is used
            for the pml parameter in both the horizontal and vertical
            directions.  If alpha_vert is given, this alpha is used only for
            the pml in the horizontal direction.  Note that for radial pml,
            this alpha is used exclusively.  The default is 0 (pml turned off).

        alpha_vert : complex, optional
            Strength of pml in the vertical direction. Used only for square
            pml.  The default is None.

        pml_type : str, optional
            String describing shape of pml. Allowed values are 'square' and
            'radial'. If not provided, current pml_type for mesh is used.
            The default is None.

        npts : int, optional
            Number of contour points. The default is 4.

        nspan : int, optional
            Number of vectors being sought. The default is 5.

        niterations : int, optional
            Number of iterations for feast. The default is 10.

        use_P : bool, optional
            Use stored spectral projector. The default is False.

        use_Ys : bool, optional
            Use stored vectors (both left and right). The default is False.

        set_P : bool, optional
            Set currently created projector as attribute. Overwrites previously
            stored projector. The default is False.

        set_Ys : TYPE, optional
            Set vectors found by feast as attribute. Overwrites previously
            stored vectors. The default is False.

        eps_tv : coefficient function, optional
            Transverse permittivity matrix. This should be a 2x2 matrix given
            as a ngsolve coefficient function, which can be created by:

                eps_tv = ng.CoefficientFunction((a,b,c,d), dims=(2,2)).

            If not given, method assumes it to be diagonal and isotropic with
            entries all equal to epsilon_r = n**2.  The default is None.

        eps_phi : coefficient function, optional
            Longitudinal permittivity. If not given, method assumes it to be
            equal to relative permittivity given from refractive index function
            n, ie eps_z = n**2.  The default is None.

        rhoinv : float, optional
            Float between zero and one for creation of elliptical contour. If
            the number is close to one the ellipse is very narrow, if close to
            zero the ellipse is nearly circular. The default is 0.0.

        stop_tol : float, optional
            Tolerance for terminating feast iterations. The default is 1e-13.

        quadrule : str, optional
            Quadrature rule for contour. If using ellipses, one should set this
            to be 'ellipse_trapez_shift'.  By default we use circular contours
            so the default is 'circ_trapez_shift'.

        seed : int, optional
            Seed for generation of random starting vectors. The default is 1.

        set_betas : bool, optional
            Set found betas as attribute. The default is False.

        n_restarts : int, optional
            Number of times to restart feast algorithm if it does not converge
            within provided number of iterations. The default is 0.

        guided: bool, optional
            Determines if we seek guided or leaky modes.  If we seek guided
            modes, type1 keyword is set to false for transverse electric field
            and set to true if we seek leaky modes. This seems to be necessary,
            but uncertain as to why.

        dirichlet : str, optional
            String giving computational boundaries on which to set Dirichlet
            conditions. Note that this only places those conditions on the
            z-component of the fields.  The default is ''.

        **feastkwargs : keyword arguments
            Further arguments for the feast algorithm.

        Returns
        -------
        betas : list
            List of complex estimates of propagation constants.
        y : span
            Estimated mode profiles.
        yl : span
            Estimated mode profiles (from left eigenvectors).
        hist : dict
            Dictionary of relevant convergence data from feast.

        """
        if not use_P:
            # Set PML functions
            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert)

            curl_pml = pml_functions['curl_pml']
            det = pml_functions['det']
            J = pml_functions['J']

            r = ng.x + R_bend
            r_pml = pml_functions['x_pml']

            t = ng.specialcf.tangential(2)

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            ds = ng.ds(definedon=self.mesh.Boundaries('OuterCircle'))

            k0 = self.k0 * self.scale
            eps_r = self.N ** 2

            if eps_tv is None:
                eps_tv = ng.CoefficientFunction((eps_r, 0, 0, eps_r),
                                                dims=(2, 2))
            if eps_phi is None:
                eps_phi = eps_r

            TVE = ng.HCurl(self.mesh, order=p, type1=not guided, complex=True)
            TVH = ng.VectorH1(self.mesh, order=p, complex=True)
            Z = ng.H1(self.mesh, order=p, complex=True)

            EH = ng.FESpace([TVE, Z, TVH, Z])

            E, e, H, h = EH.TrialFunction()

            D, d, G, g = EH.TestFunction()

            Hr, Hy = H[:]
            Gr, Gy = G[:]

            Er, Ey = E[:]
            Dr, Dy = D[:]

            # Note below that S is the r coordinate with PML added

            A0 = ng.BilinearForm(EH, check_unused=False)
            A0 += r * (e * self.curl(G, space='vech1') + k0 * H * G) * dx_int
            A0 += (g * ng.curl(E) + k0 * h * g) * dx_int
            A0 += r * (h * ng.curl(D) + k0 * eps_tv * E * D) * dx_int
            A0 += (d * self.curl(H, space='vech1') +
                   k0 * eps_phi * e * d) * dx_int

            A0 += r_pml * (e * curl_pml(G, space='vech1') +
                           k0 * H * G) * det * dx_pml
            A0 += (g * curl_pml(E, space='hcurl') + k0 * h * g) * det * dx_pml
            A0 += r_pml * (h * curl_pml(D, space='hcurl') + k0 *
                           eps_tv * E * D) * det * dx_pml
            A0 += (d * curl_pml(H, space='vech1') + k0 *
                   eps_phi * e * d) * det * dx_pml

            A0 += r_pml * e * G * (J * t) * ds
            A0 += r_pml * h * D.Trace() * (J * t) * ds

            A1 = ng.BilinearForm(EH, check_unused=False)
            A1 += -1j * R_bend * (Ey * Gr - Er * Gy) * dx_int
            A1 += -1j * R_bend * (Hy * Dr - Hr * Dy) * dx_int

            A1 += -1j * R_bend * (Ey * Gr - Er * Gy) * det * dx_pml
            A1 += -1j * R_bend * (Hy * Dr - Hr * Dy) * det * dx_pml
            AA = [A0, A1]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGGeneral(EH, A0.mat, A1.mat, radius=radius,
                                      center=center,
                                      npts=npts, rhoinv=rhoinv,
                                      quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            Y = NGvecs(EH, nspan)
            Yl = Y.create()
            Y.setrandom(seed=seed)
            Yl.setrandom(seed=seed)
        else:
            print('Using stored vectors.\n')
            Y = self.Y
            Yl = self.Yl

        betas, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                                     nrestarts=n_restarts,
                                     niterations=niterations, **feastkwargs)

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, Y, Yl, hist

    def guidedvecmodesystem(self, p):
        """Set system for guided vector modes."""

        n = self.N  # refractive index function
        n2 = n*n

        X = ng.HCurl(self.mesh, order=p+1-max(1-p, 0), type1=True,
                     dirichlet='OuterCircle', complex=True)
        Y = ng.H1(self.mesh, order=p+1, dirichlet='OuterCircle', complex=True)

        E, v = X.TnT()
        phi, psi = Y.TnT()

        A = ng.BilinearForm(X)
        A += (ng.curl(E) * ng.curl(v) + self.V * E * v) * ng.dx

        M = ng.BilinearForm(X)
        M += E * v * ng.dx

        C = ng.BilinearForm(trialspace=Y, testspace=X)
        C += ng.grad(phi) * v * ng.dx

        B = ng.BilinearForm(trialspace=X, testspace=Y)
        B += -n2 * E * ng.grad(psi) * ng.dx

        D = ng.BilinearForm(Y)
        D += n2 * phi * psi * ng.dx

        with ng.TaskManager():
            A.Assemble()
            M.Assemble()
            B.Assemble()
            C.Assemble()
            D.Assemble()
            Dinv = D.mat.Inverse(Y.FreeDofs())

        # resolvent of the vector mode problem --------------------------

        class ResolventVectorMode():

            # static resolvent class attributes, same for all class objects
            XY = ng.FESpace([X, Y])
            wrk1 = ng.GridFunction(XY)
            wrk2 = ng.GridFunction(XY)
            tmpY1 = ng.GridFunction(Y)
            tmpY2 = ng.GridFunction(Y)
            tmpX1 = ng.GridFunction(X)

            def __init__(selfr, z, V, n):
                n2 = n*n
                XY = ng.FESpace([X, Y])
                (E, phi), (v, psi) = XY.TnT()
                selfr.zminusOp = ng.BilinearForm(XY)
                selfr.zminusOp += (z * E * v - ng.curl(E) * ng.curl(v)
                                   - V * E * v - ng.grad(phi) * v
                                   - n2 * phi * psi + n2 * E *
                                   ng.grad(psi)) * ng.dx
                with ng.TaskManager():
                    selfr.zminusOp.Assemble()
                    selfr.R = selfr.zminusOp.mat.Inverse()

            def act(selfr, v, Rv, workspace=None):
                if workspace is None:
                    Mv = ng.MultiVector(v._mv[0], v.m)
                else:
                    Mv = workspace._mv[:v.m]

                with ng.TaskManager():
                    Mv[:] = M.mat * v._mv
                    for i in range(v.m):
                        selfr.wrk1.components[0].vec[:] = Mv[i]
                        selfr.wrk1.components[1].vec[:] = 0
                        selfr.wrk2.vec.data = selfr.R * selfr.wrk1.vec
                        Rv._mv[i][:] = selfr.wrk2.components[0].vec
                    Rv.zerobdry()

            def adj(selfr, v, RHv, workspace=None):
                if workspace is None:
                    Mv = ng.MultiVector(v._mv[0], v.m)
                else:
                    Mv = workspace._mv[:v.m]
                with ng.TaskManager():
                    Mv[:] = M.mat * v._mv
                    for i in range(v.m):
                        selfr.wrk1.components[0].vec[:] = Mv[i]
                        selfr.wrk1.components[1].vec[:] = 0
                        selfr.wrk2.vec.data = selfr.R.H * selfr.wrk1.vec
                        RHv._mv[i][:] = selfr.wrk2.components[0].vec
                    RHv.zerobdry()

            def rayleigh_nsa(selfr, ql, qr, qAq=not None, qBq=not None,
                             workspace=None):
                """
                Return qAq[i, j] = (𝒜 qr[j], ql[i]) with 𝒜 =  (A - C D⁻¹ B) E
                and qBq[i, j] = (M qr[j], ql[i]). """
                if workspace is None:
                    Aqr = ng.MultiVector(qr._mv[0], qr.m)
                else:
                    Aqr = workspace._mv[:qr.m]

                if qAq is not None:
                    Aqr[:] = A.mat * qr._mv
                    for i in range(qr.m):
                        selfr.tmpY1.vec.data = B.mat * qr._mv[i]
                        selfr.tmpY2.vec.data = Dinv * selfr.tmpY1.vec
                        selfr.tmpX1.vec.data = C.mat * selfr.tmpY2.vec
                        Aqr[i].data -= selfr.tmpX1.vec
                    qAq = ng.InnerProduct(Aqr, ql._mv).NumPy().T

                if qBq is not None:
                    Bqr = Aqr
                    Bqr[:] = M.mat * qr._mv
                    qBq = ng.InnerProduct(Bqr, ql._mv).NumPy().T

                return (qAq, qBq)

            def rayleigh(selfr, q, workspace=None):
                return selfr.rayleigh_nsa(q, q, workspace=workspace)

        # resolvent class definition done -------------------------------

        return ResolventVectorMode, M.mat, A.mat, B.mat, C.mat, D.mat, Dinv

    def guidedvecmodes(self, rad, ctr, p=3,  seed=1, npts=8, nspan=20,
                       within=None, rhoinv=0.0, quadrule='circ_trapez_shift',
                       verbose=True, inverse='umfpack',
                       hermitian=True, **feastkwargs):

        R, M, A, B, C, D, Dinv = self.guidedvecmodesystem(p)
        X, Y = R.XY.components

        print('Using FEAST to search for vector guided modes in')
        print('circle of radius', rad, 'centered at ', ctr)
        print('assuming not more than %d modes in this interval' % nspan)

        P = SpectralProjNGR(lambda z: R(z, self.V, self.index),
                            radius=rad, center=ctr, npts=npts,
                            within=within, rhoinv=rhoinv, quadrule=quadrule,
                            inverse=inverse, verbose=verbose)

        E = NGvecs(X, nspan, M=M)
        E.setrandom(seed=seed)

        Zsqrs, E, history, _ = P.feast(E, hermitian=hermitian, **feastkwargs)
        betas = self.betafrom(Zsqrs)

        phi = NGvecs(Y, E.m)
        BE = phi.zeroclone()
        BE._mv[:] = -B * E._mv
        phi._mv[:] = Dinv * BE._mv

        return betas, Zsqrs, E, phi, R

    def naive_guidedvecmodes(self, rad, ctr, p=3,  seed=1, npts=8, nspan=20,
                             within=None, rhoinv=0.0, stop_tol=1e-9,
                             quadrule='circ_trapez_shift', verbose=True,
                             niterations=10, nrestarts=0,
                             inverse='umfpack', **feastkwargs):

        n = self.index  # refractive index function
        n2 = n*n

        X = ng.HCurl(self.mesh, order=p+1-max(1-p, 0), type1=True,
                     dirichlet='OuterCircle', complex=True)
        Y = ng.H1(self.mesh, order=p+1, dirichlet='OuterCircle', complex=True)
        XY = ng.FESpace([X, Y])

        E, phi = XY.TrialFunction()
        v, psi = XY.TestFunction()

        A = ng.BilinearForm(XY)
        A += (ng.curl(E) * ng.curl(v) + self.V * E * v) * ng.dx
        A += ng.grad(phi) * v * ng.dx
        A += n2 * phi * psi * ng.dx
        A += -n2 * E * ng.grad(psi) * ng.dx

        B = ng.BilinearForm(XY)
        B += E * v * ng.dx

        with ng.TaskManager():
            A.Assemble()
            B.Assemble()
        P = SpectralProjNGGeneral(XY, A.mat, B.mat, center=ctr,
                                  radius=rad, npts=npts)

        Ys = NGvecs(XY, nspan)
        Yls = Ys.create()
        Ys.setrandom(seed=1)
        Yls.setrandom(seed=1)

        Zsqrs, Ys, hist, Yls = P.feast(Ys, Yls, hermitian=False,
                                       nrestarts=nrestarts,
                                       niterations=niterations,
                                       stop_tol=stop_tol)

        # Return data in same format as guidedvecmodes (sub hist for R)
        betas = self.betafrom(Zsqrs)
        m = len(Ys)
        E = NGvecs(X, m)
        phi = NGvecs(Y, m)

        for i in range(len(Ys)):
            E._mv[i].data = (Ys[i].components[0]).vec.data
            phi._mv[i].data = (Ys[i].components[1]).vec.data

        return betas, Zsqrs, E, phi, hist
