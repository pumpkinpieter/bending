#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 16 20:19:59 2022

@author: pv


"""
import ngsolve as ng
import numpy as np
from pyeigfeast.spectralproj import SpectralProjNGPoly
from pyeigfeast.spectralproj import SpectralProjNGPolyGeneral
from pyeigfeast.spectralproj.ngs import NGvecs, SpectralProjNG


class Scalar_Mode():
    """Class containing scalar mode finding functions, bent and unbent."""

    def __init__(self):
        super(Scalar_Mode, self).__init__()

    def transverse_from_coupled_long(self, y, beta):
        """Get transverse fields from longitudinal components y and (scaled)
        propagation constants beta."""
        Ez, Hz = (y).components[:]

        k = self.k0 * self.N * self.scale
        k0 = self.k0 * self.scale
        rot = self.rot
        beta = complex(beta)
        eps_r = self.N**2

        Etv = -1/(k**2 - beta**2) * (1j * beta * ng.grad(Ez) - k0 * rot(Hz))
        Htv = -1/(k**2 - beta**2) * (1j * beta *
                                     ng.grad(Hz) - k0 * eps_r * rot(Ez))
        return Etv, Htv

    def polar_transverse(self, Fx, Fy):
        """Give radial transverse field components from cartesian."""
        theta = ng.log(ng.x + 1j * ng.y).imag

        Fr = Fx * ng.cos(theta) + Fy * ng.sin(theta)
        Fphi = -Fx * ng.sin(theta) + Fy * ng.cos(theta)

        return Fr, Fphi

    # Scalar Modefinding functions ######################################

    def polypmlsystem(self, p, alpha=1):
        """
        Returns AA, X

          AA is a list of 4 cubic matrix polynomial coefficients on FE space X
        """
        grad = ng.grad
        V = (self.scale * self.k0)**2 * (self.n0**2 - self.N**2)
        dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))
        dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
        R = self.R
        s = 1 + 1j * alpha
        x = ng.x
        y = ng.y
        r = ng.sqrt(x*x+y*y) + 0j
        X = ng.H1(self.mesh, order=p, complex=True)
        u, v = X.TnT()
        ux, uy = grad(u)
        vx, vy = grad(v)

        AA = [ng.BilinearForm(X, check_unused=False)]
        AA[0] += (s*r/R) * grad(u) * grad(v) * dx_pml
        AA[0] += s * (r-R)/(R*r*r) * (x*ux+y*uy) * v * dx_pml
        AA[0] += s * (R-2*r)/r**3 * (x*ux+y*uy) * (x*vx+y*vy) * dx_pml
        AA[0] += -s**3 * (r-R)**2/(R*r) * u * v * dx_pml

        AA += [ng.BilinearForm(X)]
        AA[1] += grad(u) * grad(v) * dx_int
        AA[1] += V * u * v * dx_int
        AA[1] += 2 * (r-R)/r**3 * (x*ux+y*uy) * (x*vx+y*vy) * dx_pml
        AA[1] += 1/r**2 * (x*ux+y*uy) * v * dx_pml
        AA[1] += -2*s*s*(r-R)/r * u * v * dx_pml

        AA += [ng.BilinearForm(X, check_unused=False)]
        AA[2] += R/s/r**3 * (x*ux+y*uy) * (x*vx+y*vy) * dx_pml
        AA[2] += -R*s/r * u * v * dx_pml

        AA += [ng.BilinearForm(X, check_unused=False)]
        AA[3] += -u * v * dx_int

        with ng.TaskManager():
            for i in range(len(AA)):
                try:
                    AA[i].Assemble()
                except Exception:
                    print('*** Trying again with larger heap')
                    ng.SetHeapSize(int(1e9))
                    AA[i].Assemble()

        return AA, X

    def leakymode(self, p, ctr=2, rad=0.1, alpha=1, npts=8,
                  use_P=False, use_Ys=False, within=None, rhoinv=0.0,
                  quadrule='circ_trapez_shift', nspan=5, seed=1,
                  inverse=None, set_P=False, set_Ys=False,
                  set_betas=False, **feastkwargs):
        """
        Solve the polynomial PML eigenproblem to compute leaky modes with
        losses [Nannen+Wess]. A custom polynomial feast uses the given
        centers and radii to search for the modes.

        PARAMETERS:

        p:        Polynomial degree of finite elements.
        alpha:    PML strength.
        nspan:    Dimension of random initial eigenspace iterate.
        seed:     Fix seed for reproducing random initial iterate.
        npts, ctrs, radi, within, rhoinv, quadrule:
                  These paramaters are passed to SpectralProjNGPoly
                  constructor. See documentation there.
        feastkwargs: Further keyword arguments passed to the feast(...)
                  method of the spectral projector. See documentation there.

        OUTPUTS:  Z, y, yl, beta, P, moreoutputs

        Z: nondimensional polynomial eigenvalue
        y: right eigenspan
        yl: left eigenspan
        beta: physical propagation constant
        P: the SpectralProjNGPoly object used to compute Z
        moreoutputs: dictionary of more outputs

        """

        print('ModeSolver.leakymode called on object with these settings:\n',
              self)
        if self.pml_type != 'radial':
            print('Leaky mode method requires radial pml, changing mesh.\n')
            self.pml_type = 'radial'
            self.reset_mesh()

        if not use_P:
            print('Creating Spectral Projector.\n')
            AA, X = self.polypmlsystem(p=p, alpha=alpha)
            X3 = ng.FESpace([X, X, X])
            print('Set freq-dependent PML with p=', p, ' alpha=', alpha,
                  'and thickness=%.3f' % (self.Rout-self.R))

            P = SpectralProjNGPoly(AA, X, radius=rad, center=ctr, npts=npts,
                                   within=within, rhoinv=rhoinv,
                                   quadrule=quadrule, inverse=inverse)
            if set_P:
                self.P = P
        else:
            P = self.P
            print('Using stored Spectral Projector.\n')

        if not use_Ys:
            Y = NGvecs(X3, nspan)
            Yl = Y.create()
            Y.setrandom(seed=seed)
            Yl.setrandom(seed=seed)
        else:
            print('Using stored vectors.')
            Y = self.Y
            Yl = self.Yl

        Z, Y, hist, Yl = P.feast(Y, Yl=Yl, hermitian=False,
                                 **feastkwargs)
        ews, cgd = hist[-2], hist[-1]
        if not cgd:
            print('*** Iterations did not converge')

        y = P.first(Y)
        yl = P.last(Yl)
        y.centernormalize(self.mesh(0, 0))
        yl.centernormalize(self.mesh(0, 0))

        print('Results:\n Z:', Z)
        beta = self.betafrom(Z**2)
        print(' beta:', beta)
        print(' CL dB/m:', 20 * beta.imag / np.log(10))

        bdrnrm = self.boundarynorm(y)
        if np.max(bdrnrm) > 1e-6:
            print('*** Mode boundary L2 norm > 1e-6!')
        est_decay = self.estimatepolypmldecay(Z, alpha)

        moreoutputs = {'longY': Y, 'longYl': Yl,
                       'ewshistory': ews, 'bdrnorm': bdrnrm,
                       'converged': cgd, 'est_decay': est_decay}
        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = beta
        return Z, y, yl, beta, P, moreoutputs

    def selfadjsystem(self, p):

        V = (self.scale * self.k0)**2 * (self.n0**2 - self.N**2)
        X = ng.H1(self.mesh, order=p, dirichlet='OuterCircle', complex=True)
        u, v = X.TnT()
        A = ng.BilinearForm(X)
        A += ng.grad(u) * ng.grad(v) * ng.dx + V*u*v * ng.dx
        B = ng.BilinearForm(X)
        B += u * v * ng.dx
        with ng.TaskManager():
            A.Assemble()
            B.Assemble()

        return A, B, X

    def selfadjmodes(self, interval=(-10, 0), p=3,  seed=1, npts=20, nspan=15,
                     within=None, rhoinv=0.0, quadrule='circ_trapez_shift',
                     verbose=True, inverse='umfpack', **feastkwargs):
        """
        Search for guided modes in a given "interval", which is to be
        input as a tuple: interval=(left, right). These modes solve

        -Δu + V u = Z² u

        with zero dirichlet boundary conditions (no PML, no loss) at the
        outer boundary of the computational domain.

        The computation is done using Lagrangre finite elements of degree "p"
        (with no PML) using selfadjoint FEAST with a random span of "nspan"
        vectors (and using the remaining parameters, which are simply
        passed to feast).

        OUTPUTS:

        betas, Zsqrs, Y:
            betas[i] give the i-th real-valued propagation constant, and
            Zsqrs[i] gives the feast-computed i-th nondimensional Z² value
            in "interval". The corresponding eigenmode is i-th component
            of the span object Y.

        """

        a, b, X = self.selfadjsystem(p)
        left, right = interval
        print('Running selfadjoint FEAST to capture guided modes in ' +
              '({},{})'.format(left, right))
        print('assuming not more than %d modes in this interval' % nspan)
        ctr = (right+left)/2
        rad = (right-left)/2
        P = SpectralProjNG(X, a.mat, b.mat,
                           radius=rad, center=ctr, npts=npts,
                           reduce_sym=True, within=within, rhoinv=rhoinv,
                           quadrule=quadrule, inverse=inverse, verbose=verbose)
        Y = NGvecs(X, nspan, M=b.mat)
        Y.setrandom(seed=seed)
        Zsqrs, Y, history, _ = P.feast(Y, hermitian=True, **feastkwargs)
        betas = self.betafrom(Zsqrs)

        return betas, Zsqrs, Y

    # Bent Modefinder #################

    def bent_mode(self, R_bend, p, center, radius, alpha=0, alpha_vert=None,
                  pml_type=None, npts=4, nspan=5, niterations=10,
                  use_P=False, use_Ys=False, set_P=False, set_Ys=False,
                  within=None, rhoinv=0.0, quadrule='circ_trapez_shift',
                  seed=1, set_betas=False, n_restarts=0, stop_tol=1e-13,
                  dg=False, **feastkwargs):
        """
        Find modes of fiber with given (non-dimensional) bend radius R_bend.

        Seeks propagation constants at given center and radius in the complex
        plane.  PML can be square or radial, though square is currently the
        recommended PML type for bending.

        Default boundary conditions for H1 can be overridden by setting the
        keyword argument dg to True.  The modes may then display oscillatory
        and/or steeply increasing/decreasing behavior at the boundary. If not
        over-ridden, use of PML is as in leakymode: PML enforces decay and we
        can measure boundary integral.

        Parameters
        ----------
        R_bend : float
            Non Dimensional bend radius.
        p : int
            Order of polynomials used to approximate mode.
        center : complex
            Center of contour in complex plane for search.
        radius : float
            Radius of contour in complex plane for search.
        alpha : float or complex, optional
            PML strength.  For square PML, this is the strength in the
            horizontal direction. Default is 0.0, (pml turned off).
        alpha_vert : float or complex, optional
            PML strength in the vertical direction for square PML. The default
            is None, in which case alpha_vert is set to alpha.
        pml_type : str, optional
            PML type, either 'radial' or 'square'. The default is None, in
            which case the current PML is used.
        use_P : bool, optional
            Use stored spectral projector. The default is False.
        use_Ys : bool, optional
            Use stored vectors. The default is False.
        set_P : bool, optional
            Set current spectral projector as attribute. The default is False.
        set_Ys : bool, optional
            Set current vectors as attribute. The default is False.
        set_betas : bool, optional
            Set current propagation constants as attribute. The default is
            False.
        dg : bool, optional
            Override default boundary behavior of H1 (flat at boundary).
            Default is False.
        stop_tol : float, optional
            Tolerance for terminating feast.  Default is 1e-13.
        **feastkwargs : args
            Arguments for feast, see class SpectralProj.

        Returns
        -------
        betas : array complex
            Propagation constants found by Feast.
        y : Span
            Eigenvectors found by feast.
        yl : Span
            Left eigenvectors found by feast.
        hist : dict
            Feast history.
        bdry_norm : float
            Boundary norm of eigenvectors.

        """

        if not use_P:
            # Set PML functions
            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert,
                                                   R_bend)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert, R_bend)

            grad_pml, det = pml_functions['grad_pml'], pml_functions['det']
            r_pml, J = pml_functions['x_pml'], pml_functions['J']

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            ds = ng.ds(definedon=self.mesh.Boundaries(
                'OuterCircle'), skeleton=dg)
            n = ng.specialcf.normal(2)

            r = ng.x + R_bend
            k = self.k0 * self.N * self.scale

            # Create Bilinear Forms
            X = ng.H1(self.mesh, order=p, complex=True, dgjumps=dg)
            u, v = X.TnT()

            A0 = ng.BilinearForm(X, check_unused=False)
            A0 += -r * ng.grad(u) * ng.grad(v) * dx_int
            A0 += k**2 * r * u * v * dx_int

            A0 += - r_pml * grad_pml(u) * grad_pml(v) * det * dx_pml
            A0 += k**2 * r_pml * u * v * det * dx_pml
            A0 += r_pml * v * grad_pml(u, boundary=True) * (J * n) * ds

            A1 = ng.BilinearForm(X, check_unused=False)
            A1 += 0 * u * v * ng.dx

            A2 = ng.BilinearForm(X, check_unused=False)
            A2 += - R_bend ** 2 / r * u * v * dx_int
            A2 += - R_bend ** 2 / r_pml * u * v * det * dx_pml

            AA = [A0, A1, A2]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGPolyGeneral(AA, X, radius=radius, center=center,
                                          npts=npts, rhoinv=rhoinv,
                                          quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            X2 = ng.FESpace([X, X])
            Y = NGvecs(X2, nspan)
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

        y.centernormalize(self.mesh(0, 0))
        yl.centernormalize(self.mesh(0, 0))

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        bdry_norm = self.boundarynorm(y)
        if np.max(bdry_norm) > 1e-6:
            print('*** Bent Mode boundary L2 norm > 1e-6.')

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, y, yl, hist, bdry_norm

    def coupled_long(self, p, center, radius, alpha=0, alpha_vert=None,
                     pml_type=None, npts=4, nspan=5, niterations=10,
                     use_P=False, use_Ys=False, set_P=False, set_Ys=False,
                     within=None, rhoinv=0.0, quadrule='circ_trapez_shift',
                     seed=1, set_betas=False, n_restarts=0, stop_tol=1e-13,
                     dirichlet='', **feastkwargs):
        """
        Find modes and propagation constants for fiber using longitudinal
        components of electric and magnetic fields.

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

        Raises
        ------
        ValueError
            This method requires a step refractive index profile with exactly
            two values, and raises an error if this is not the case.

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
        if len(set(self.refractive_index_dict.values())) != 2:
            raise ValueError('Only implemented for step index fibers with \
exactly two distinct refractive indices.\n')
        n_low = min(list(self.refractive_index_dict.values()))
        n_high = max(list(self.refractive_index_dict.values()))

        if not use_P:
            # Set PML functions
            if pml_type is not None:
                self.pml_type = pml_type
                self.reset_mesh()
                pml_functions = self.pml_functions(pml_type, alpha, alpha_vert)
            else:
                pml_functions = self.pml_functions(self.pml_type, alpha,
                                                   alpha_vert)

            rot, rot_pml = self.rot, pml_functions['rot_pml']
            grad_pml, det = pml_functions['grad_pml'], pml_functions['det']
            J = pml_functions['J']

            # Set Integration regions
            dx_int = ng.dx(definedon=~self.mesh.Materials('Outer'))
            dx_pml = ng.dx(definedon=self.mesh.Materials('Outer'))

            ds = ng.ds(definedon=self.mesh.Boundaries(
                'OuterCircle'), skeleton=True)

            n = ng.specialcf.normal(2)
            t = ng.specialcf.tangential(2)

            k2 = self.k0 * n_high * self.scale
            k1 = self.k0 * n_low * self.scale
            k0 = self.k0 * self.scale

            def opp(n):
                if n == n_high:
                    return n_low
                elif n == n_low:
                    return n_high
                else:
                    raise ValueError('Only two values for n allowed.')

            k_opp = ng.CoefficientFunction(
                [self.k0 * opp(n) * self.scale
                 for n in self.refractive_index_dict.values()])
            eps_r = self.N ** 2

            Ez = ng.H1(self.mesh, order=p, dirichlet=dirichlet,
                       complex=True, dgjumps=True)
            Hz = ng.H1(self.mesh, order=p, dirichlet=dirichlet,
                       complex=True, dgjumps=True)

            EH = ng.FESpace([Ez, Hz])
            E, H = EH.TrialFunction()
            e, h = EH.TestFunction()

            A0 = ng.BilinearForm(EH, check_unused=False)

            A0 += k0 * eps_r * k2**2 * k1**2 * E * e * dx_int
            A0 += -k0 * eps_r * k_opp**2 * ng.grad(E) * ng.grad(e) * dx_int
            A0 += k0 * k2**2 * k1**2 * H * h * dx_int
            A0 += -k0 * k_opp**2 * ng.grad(H) * ng.grad(h) * dx_int

            A0 += k0 * eps_r * k2**2 * k1**2 * E * e * det * dx_pml
            A0 += -k0 * eps_r * k_opp**2 * \
                grad_pml(E) * grad_pml(e) * det * dx_pml
            A0 += k0 * k2**2 * k1**2 * H * h * det * dx_pml
            A0 += -k0 * k_opp**2 * grad_pml(H) * grad_pml(h) * det * dx_pml

            A0 += k0 * eps_r * k2**2 * e * \
                grad_pml(E, boundary=True) * (J * n) * ds
            A0 += k0 * k2**2 * h * grad_pml(H, boundary=True) * (J * n) * ds

            A1 = ng.BilinearForm(EH, check_unused=False)

            A1 += -k_opp**2 * 1j * rot(H) * ng.grad(e) * dx_int
            A1 += -k_opp**2 * 1j * rot(E) * ng.grad(h) * dx_int

            A1 += -k_opp**2 * 1j * rot_pml(H) * grad_pml(e) * det * dx_pml
            A1 += -k_opp**2 * 1j * rot_pml(E) * grad_pml(h) * det * dx_pml

            A1 += k2**2 * 1j * e * grad_pml(H, boundary=True) * (J * t) * ds
            A1 += k2**2 * 1j * h * grad_pml(E, boundary=True) * (J * t) * ds

            A2 = ng.BilinearForm(EH, check_unused=False)

            A2 += -k0 * (k2**2 + k1**2) * eps_r * E * e * dx_int
            A2 += k0 * eps_r * ng.grad(E) * ng.grad(e) * dx_int

            A2 += -k0 * (k2**2 + k1**2) * H * h * dx_int
            A2 += k0 * ng.grad(H) * ng.grad(h) * dx_int

            A2 += -k0 * (k2**2 + k1**2) * eps_r * E * e * det * dx_pml
            A2 += k0 * eps_r * grad_pml(E) * grad_pml(e) * det * dx_pml

            A2 += -k0 * (k2**2 + k1**2) * H * h * det * dx_pml
            A2 += k0 * grad_pml(H) * grad_pml(h) * det * dx_pml

            # Possibly set to zero for PML
            A2 += -k0 * eps_r * e * grad_pml(E, boundary=True) * (J * n) * ds
            # Possibly set to zero for PML
            A2 += -k0 * h * grad_pml(H, boundary=True) * (J * n) * ds

            A3 = ng.BilinearForm(EH, check_unused=False)

            A3 += 1j * rot(H) * ng.grad(e) * dx_int
            A3 += 1j * rot(E) * ng.grad(h) * dx_int

            A3 += 1j * rot_pml(H) * grad_pml(e) * det * dx_pml
            A3 += 1j * rot_pml(E) * grad_pml(h) * det * dx_pml

            A3 += -1j * e * grad_pml(H, boundary=True) * (J * t) * ds
            A3 += -1j * h * grad_pml(E, boundary=True) * (J * t) * ds

            A4 = ng.BilinearForm(EH, check_unused=False)
            A4 += k0 * eps_r * E * e * dx_int
            A4 += k0 * H * h * dx_int

            A4 += k0 * eps_r * E * e * det * dx_pml
            A4 += k0 * H * h * det * dx_pml

            AA = [A0, A1, A2, A3, A4]

            with ng.TaskManager():
                for i in range(len(AA)):
                    try:
                        AA[i].Assemble()
                    except Exception:
                        print('*** Trying again with larger heap')
                        ng.SetHeapSize(int(1e9))
                        AA[i].Assemble()

            P = SpectralProjNGPolyGeneral(AA, EH, radius=radius, center=center,
                                          npts=npts, rhoinv=rhoinv,
                                          quadrule=quadrule)
            if set_P:
                self.P = P
        else:
            print('Using stored Projector.\n')
            P = self.P

        if not use_Ys:
            EH4 = ng.FESpace([EH, EH, EH, EH])
            Y = NGvecs(EH4, nspan)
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

        y.centernormalize(self.mesh(0, 0))
        yl.centernormalize(self.mesh(0, 0))

        print(' betas:', betas / self.scale)
        print(' CL dB/m:', self.CL(betas / self.scale))

        if set_Ys:
            self.Y = Y
            self.Yl = Yl
        if set_betas:
            self.betas = betas

        return betas, y, yl, hist
