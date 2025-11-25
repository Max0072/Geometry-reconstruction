import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull


def get_points_from_file(path):
    points = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x_str, y_str = line.split()  # разбиваем по пробелу
            x, y = float(x_str), float(y_str)  # преобразуем в числа
            points.append([x, y])
    return np.array(points)


def delaunay_convex_hull(points):
    pts = np.asarray(points, dtype=float)  # (n, 2)

    # 1. project points onto the paraboloid (z = x^2 + y^2)
    z = np.sum(pts ** 2, axis=1)
    projected = np.column_stack([pts, z])  # (n, 3)

    # 2. Build 3d convex hull
    hull = ConvexHull(projected)

    # hull.equations: [a, b, c, d], where a*x + b*y + c*z + d = 0,
    equations = hull.equations  # (n_faces, 4)
    normals_z = equations[:, 2]  # the coefficient of "z"

    # 3. Take edges with the normal pointing downwards.
    mask_lower = normals_z < 0
    triangles = hull.simplices[mask_lower]  # indices of initial points

    return triangles


def get_voronoi_points_from_triangles(points, triangles):
    voronoi_points = []

    # Get the center of the circumscribed circle for every triangle
    for triangle in triangles:
        i, j, k = triangle
        ax, ay = points[i]
        bx, by = points[j]
        cx, cy = points[k]
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        vx = ((ax ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay) + (cx ** 2 + cy ** 2) * (ay - by)) / d
        vy = ((ax ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax - cx) + (cx ** 2 + cy ** 2) * (bx - ax)) / d
        voronoi_points.append([vx, vy])

    return voronoi_points


def crust_2d(points):
    # 1. Build delaunay triangulation
    delaunay_triangles = delaunay_convex_hull(points)

    # 2. Get voronoi points
    voronoi_points = get_voronoi_points_from_triangles(points, delaunay_triangles)

    # 3. Concatenate all points
    all_points = np.vstack([np.array(points), np.array(voronoi_points)])

    # 4. Build new delaunay triangulation
    all_delaunay_triangles = (delaunay_convex_hull(all_points))

    lp = len(points)
    v_i = set(range(lp, lp+len(voronoi_points))) # indexes of voronoi points
    all_edges = edges_from_triangles(all_delaunay_triangles)

    # Get edges without voronoi points
    final_edges = []
    for x, y in all_edges:
        if x not in v_i and y not in v_i:
            x, y = sorted((x, y))
            final_edges.append([x, y])
    return final_edges


def edges_from_triangles(triangles):
    edges = set()
    for tri in triangles:
        for a, b in ((tri[0], tri[1]),
                     (tri[1], tri[2]),
                     (tri[0], tri[2])):
            i, j = sorted((a, b))
            edges.add((i, j))
    return edges


def plot(points, edges):
    plt.figure()
    plt.scatter(points[:, 0], points[:, 1], s=15, label="sample points")
    for i, j in edges:
        xs = [points[i, 0], points[j, 0]]
        ys = [points[i, 1], points[j, 1]]
        plt.plot(xs, ys)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.title("2D Crust reconstruction")
    plt.legend()
    plt.show()


def main():
    points = get_points_from_file("./points.txt")
    final_edges = crust_2d(points)
    print(final_edges)
    plot(points, final_edges)


if __name__ == "__main__":
    main()
