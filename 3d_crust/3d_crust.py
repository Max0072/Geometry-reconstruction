# This is an implementation of the Cocone algorithm
import numpy as np
from pyhull.convex_hull import ConvexHull
from math import sqrt, pi

input_points = np.reshape(np.fromfile("bunny.xyz", sep=" "), (-1, 3))
X, Y, Z = np.transpose(input_points)

# Lift points to 4D paraboloid for Delaunay triangulation
W = X ** 2 + Y ** 2 + Z ** 2

ch = ConvexHull(np.transpose([X, Y, Z, W]).tolist())

# Filter simplices corresponding to Delaunay triangulation
ones4D = np.ones(4)
simplices = [s for s in ch.vertices if np.linalg.det([X[s], Y[s], Z[s], ones4D]) < 0]

class Pole:
    """Represents a pole with a radius and center coordinates."""
    __slots__ = ("r", "c")

    def __init__(self, r: float, c: np.ndarray):
        self.r = r
        self.c = c

class Triangle:
    """Represents a triangle as a face of a simplex, storing circumcenter information.

    Attributes:
        center_s0 (np.ndarray): The circumcenter of the first simplex defining this triangle.
        incident_vertex_s0 (int): The index of the vertex incident to the first simplex
                                  and opposite this triangle.
        center_s1 (np.ndarray | None): The circumcenter of the second simplex defining
                                      this triangle, if it exists.
    """
    __slots__ = ("center_s0", "center_s1", "incident_vertex_s0")

    def __init__(self, center_s0: np.ndarray, incident_vertex_s0: int, center_s1: np.ndarray | None = None):
        self.center_s0 = center_s0
        self.incident_vertex_s0 = incident_vertex_s0
        self.center_s1 = center_s1

    def add_second_simplex_center(self, center_s1: np.ndarray):
        """Adds the circumcenter of a second simplex that shares this triangle."""
        assert self.center_s1 is None, "Second simplex center already added."
        self.center_s1 = center_s1


def circumscribed_sphere(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, W: np.ndarray):
    A = np.zeros((3, 3))
    b = np.zeros(3)

    for i in range(3):
        A[i, 0] = 2 * (X[i + 1] - X[0])
        A[i, 1] = 2 * (Y[i + 1] - Y[0])
        A[i, 2] = 2 * (Z[i + 1] - Z[0])
        b[i] = (X[i + 1] ** 2 - X[0] ** 2) + (Y[i + 1] ** 2 - Y[0] ** 2) + (Z[i + 1] ** 2 - Z[0] ** 2)

    try:
        center = np.linalg.solve(A, b)
        r = sqrt((X[0] - center[0]) ** 2 + (Y[0] - center[1]) ** 2 + (Z[0] - center[2]) ** 2)
        return center, r

    # if the points lie on the same plane or almost on the same plane
    except np.linalg.LinAlgError:
        return np.array([0, 0, 0]), -1


# Compute poles for each vertex
poles = {}
triangles = {}
for s in simplices:
    C, r = circumscribed_sphere(X[s], Y[s], Z[s], W[s])
    for v_idx in s:
        if v_idx not in poles or poles[v_idx].r < r:
            poles[v_idx] = Pole(r, C)

    # s = [v0, v1, v2, v3] are indices of points in the current simplex
    # a, b, c are the vertices forming the triangle
    # d is the vertex opposite to the triangle in the simplex
    for a, b, c, d in (0, 1, 2, 3), (0, 2, 3, 1), (0, 1, 3, 2), (1, 2, 3, 0):
        # Get sorted vertex indices for the triangle to ensure unique key
        t_idx = tuple(sorted((s[a], s[b], s[c])))

        if t_idx in triangles:
            triangles[t_idx].add_second_simplex_center(C)
        else:
            triangles[t_idx] = Triangle(C, s[d])

# Compute estimation for normals
Nx, Ny, Nz = np.zeros(len(X)), np.zeros(len(Y)), np.zeros(len(Z))

for v_i, pole in poles.items():
    normal_vec = pole.c - np.array([X[v_i], Y[v_i], Z[v_i]])
    norm = np.linalg.norm(normal_vec)
    if norm > 0:
        normal_vec = normal_vec / norm
        Nx[v_i] = normal_vec[0]
        Ny[v_i] = normal_vec[1]
        Nz[v_i] = normal_vec[2]

def intersection_check(triangle: Triangle, vertex_idx: int, triangle_vertices_indices: tuple) -> bool:
    v = np.array([X[vertex_idx], Y[vertex_idx], Z[vertex_idx]])
    vn = np.array([Nx[vertex_idx], Ny[vertex_idx], Nz[vertex_idx]])

    v0_center = triangle.center_s0

    vec_v_to_v0 = v0_center - v
    norm_v_to_v0 = np.linalg.norm(vec_v_to_v0)

    # Handle division by zero for norm if v0_center and v are the same point
    if norm_v_to_v0 == 0:
        d0 = 0.0  # Points are coincident, assume it passes some checks depending on context
    else:
        d0 = np.dot(vn, vec_v_to_v0 / norm_v_to_v0)

    theta = pi / 8  # cocone angle

    # triangle belongs to only one simplex
    if triangle.center_s1 is None:
        idx = list(triangle_vertices_indices)
        p0, p1, p2 = np.transpose([X[idx], Y[idx], Z[idx]])
        vp1, vp2 = p1 - p0, p2 - p0

        # 'ov' is the incident_vertex for the first simplex (s[d])
        ov_idx = triangle.incident_vertex_s0
        ov = np.array([t[ov_idx] for t in (X, Y, Z)])

        pr0 = np.linalg.det([vp1, vp2, v0_center - p0])
        pr1 = np.linalg.det([vp1, vp2, ov - p0])

        if pr0 * pr1 >= 0:
            return True

        # cocone intersection test
        return -theta < d0 < theta

    v1_center = triangle.center_s1

    vec_v_to_v1 = v1_center - v
    norm_v_to_v1 = np.linalg.norm(vec_v_to_v1)

    # Handle division by zero for norm
    if norm_v_to_v1 == 0:
        d1 = 0.0
    else:
        d1 = np.dot(vn, vec_v_to_v1 / norm_v_to_v1)

    d0, d1 = sorted((d0, d1))

    # cocone intersection test
    if d1 <= -theta or d0 >= theta:
        return False

    return True

candidate_triangles = {}

for t_idx, triangle in triangles.items():
    good_triangle = True
    for v_idx in t_idx:
        if not intersection_check(triangle, v_idx, t_idx):
            good_triangle = False
            break
    if good_triangle:
        candidate_triangles[t_idx] = triangle

with open("test.off", "w") as out:
    out.write("OFF\n")
    out.write("{} {} 0\n".format(len(X), len(candidate_triangles)))

    for v in zip(X, Y, Z):
        out.write("{} {} {}\n".format(*v))

    for t_idx, trg in candidate_triangles.items():
        idx = list(t_idx)
        p0, p1, p2 = np.transpose([X[idx], Y[idx], Z[idx]])

        # Try to guess the orientation
        if trg.center_s1 is None:
            ov_idx = trg.incident_vertex_s0
            ov = np.array([t[ov_idx] for t in (X, Y, Z)])
            if np.linalg.det([p1 - p0, p2 - p0, ov - p0]) > 0:
                idx = reversed(idx)
        else:
            n = [sum(Nx[idx]), sum(Ny[idx]), sum(Nz[idx])]
            if np.linalg.det([p1 - p0, p2 - p0, n]) < 0:
                idx = reversed(idx)

        out.write("3 {} {} {}\n".format(*idx))