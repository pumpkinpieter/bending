import ngsolve as ng
import numpy as np
import netgen.meshing as ngm  # meshing module
from netgen.csg import Pnt    # Points (or mesh vertices)
from ngsolve import dx, ds, grad

from fiberamp.fiber.spectralprojpoly import SpectralProjNGPoly
from pyeigfeast.spectralproj.ngs import NGvecs

# Geometry Function #####


def make1dmesh(mesh_dict):
    """Create a 1-dimensional mesh with multiple regions defined by a mesh\
    dictionary.

    Inputs
    ------
    mesh_dict: dict
        A dictionary of information determining the structure of the 1-d mesh.
        Dictionary should have the keys "regions", "bdry_points", and
        "mesh_points" which deliver lists.  The "bdry_points" enumerate the
        points defining the regions of the mesh, "regions" gives region names
        associated to interval between key points, and "mesh_points" details
        how many meshpoints each region recieves.  For example, the dictionary:

        mesh_dict = {"bdry_points" : [1,2,3,4], "mesh_points" : [10, 20, 10],\
                     "regions": ["cladding", "core", "cladding"]}

        corresponds to a 1-d mesh with endpoints 1 and 4, with a cladding
        region between 1 and 2, a core region between 2 and 3 and a
        continuation of the cladding region between 3 and 4.  The cladding
        regions each have 10 meshpoints, while the core region has 20.

    Returns
    -------
    m: netgen.libngpy._meshing.Mesh

        A 1-dimensional mesh.

    """
    m = ngm.Mesh(dim=1)

    bdry_points = mesh_dict["bdry_points"]
    Ns = mesh_dict["mesh_points"]
    regions = mesh_dict["regions"]

    region_indices = []
    oldreg = []
    for reg in regions:
        if reg not in oldreg:       # Create regions and append index.
            idx = m.AddRegion(reg, dim=1)
            region_indices.append(idx)
            oldreg.append(reg)
        else:                       # If already created append old index
            old_idx = region_indices[oldreg.index(reg)]
            region_indices.append(old_idx)

    point_list = []
    region_list = []

    for i in range(len(bdry_points)-1):  # Append points, keep track of region
        for val in list(np.linspace(bdry_points[i], bdry_points[i+1],
                                    Ns[i]+1)[:-1]):
            point_list.append(val)
            region_list.append(region_indices[i])

    point_list.append(bdry_points[-1])  # Append right endpoint

    pnums = []
    for i in range(len(point_list)):  # Create meshpoints and collect indices
        pnums.append(m.Add(ngm.MeshPoint(Pnt(point_list[i], 0, 0))))

    for i in range(len(point_list) - 1):  # Create 1-d elements
        m.Add(ngm.Element1D([pnums[i], pnums[i+1]], index=region_list[i]))

    m.Add(ngm.Element0D(pnums[0],  index=region_list[0]))  # set left boundary
    # set right boundary
    m.Add(ngm.Element0D(pnums[-1], index=region_list[-1]))
    m.SetBCName(0, 'left')
    m.SetBCName(1, 'right')

    return m


# Solution Finding and Plotting functions ################

def modes(n_func, mesh, center=2j, rad=2, nspan=5, npts=8):
    """Find solutions to bent index fiber problem using ngsolve/polyfeast\
    method.

    Inputs
    ------
    n_func: refractive index function.
    Number of vectors for feast v_num, defaults to 3

    Returns
    -------
    z: array of eigenvalues
    yr: array of eigenvectors

    """
    # setup weak form
    V = ng.H1(mesh, complex=True)
    u, v = V.TnT()
    a = ng.BilinearForm(V, check_unused=False)
    a += (grad(u) * grad(v) - n_func * u * v) * dx

    b = ng.BilinearForm(V, check_unused=False)
    b += -1j * u * v * ds(definedon='right')
    b += -1j * u * v * ds(definedon='left')

    c = ng.BilinearForm(V, check_unused=False)
    c += -u * v * dx

    # create matrices and feed to polynomial feast solver
    a.Assemble()
    b.Assemble()
    c.Assemble()
    e = SpectralProjNGPoly([a, b, c], V, rad, center, npts=npts)

    # create larger fes space for linearized problem
    V2 = ng.FESpace([V, V])
    u0, u1 = V2.TrialFunction()
    v0, v1 = V2.TestFunction()
    B = ng.BilinearForm(V2, check_unused=False)
    B += (u0 * v0 + u1 * v1) * dx
    B.Assemble()

    # set up and run feast
    Y = NGvecs(V2, nspan, M=B.mat)
    Yl = Y.create()
    Y.setrandom()
    Yl.setrandom()
    z, Y, history, Yl = e.feast(Y, Yl=Yl, hermitian=False,
                                stop_tol=1e-13,
                                check_contour=2,
                                niterations=50, nrestarts=1)
    yr = e.first(Y)

    return z, yr


def multi_modes(S, mesh, FES, center=2j, rad=2, v_num=5):
    """Iterate above solver over list of slope values S.

    Returns sorted list of normalized vectors and associated eigenvalues.
    """
    Zs, Vecs = [], []
    for i, s in enumerate(S):
        print("------- Step %i of %i, slope %2.2f --------" % (i, len(S), s))
        zs, vecs = modes(s, center, rad, v_num)

        # normalize
        n_vecs = []

        for z, v in zip(zs, vecs):
            n_vecs.append(normalize(v, z, mesh, FES, vec=True))

        n_vecs_array = np.array(n_vecs)

        # sort by imaginary part of eigenvalues and append
        m = zs.imag.argsort()
        zs = zs[m]
        n_vecs_array = n_vecs_array[m]
        Zs.append(zs)
        Vecs.append(n_vecs_array)

    return Zs, Vecs


def normalize(y, z, mesh, FES, L=4, vec=True):
    """Normalize complex input function y to square norm 1.

    Second parameter is associated eigenvalue, which should be complex.
    If vec = False, returns complex scaled function y with square norm 1 as a
    grid function.  If vec = True, returns squared intensity of y with norm 1
    as an array.

    If z has negative imaginary part, returns grid function without scaling.
    """
    gfu = ng.GridFunction(FES)

    # If function not normalizable, return unscaled intensity profile
    if z.imag < -1e-12:

        gfu.Set(y)
        if vec is True:
            return abs(np.array(gfu.vec))**2
        else:
            return gfu

    Y = y.Norm()**2
    inner_int = ng.Integrate(Y, mesh)  # inner square integral
    outer_int = (1/(2 * z.imag)) * (Y(mesh(L)) +
                                    Y(mesh(-L)))  # outer square integral
    factor = inner_int + outer_int
    gfu.Set((1/np.sqrt(factor)) * y)

    if vec is True:
        return abs(np.array(gfu.vec))**2
    else:
        return gfu


def plotsols(vec_list, z_list, mesh):
    """Plot given list of solution vectors.  Not done yet."""
    # xs = [vtx.point[0] for vtx in mesh.vertices]
    return None
