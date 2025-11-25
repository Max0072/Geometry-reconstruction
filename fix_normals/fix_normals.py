import numpy as np

# Algorythm is implemented using the center of mass
# It works very well on convex surfaces, but can make mistakes on more complicated shapes though


def read_off(filepath):
    with open(filepath, 'r') as f:
        assert f.readline().strip() == 'OFF'
        n_vertices, n_faces = map(int, f.readline().split()[:2])
        vertices = [[float(x) for x in f.readline().split()[:3]] for _ in range(n_vertices)]
        faces = [[int(x) for x in f.readline().split()[1:4]] for _ in range(n_faces)]
        return np.array(vertices), faces


def write_off(filepath, vertices, faces):
    with open(filepath, 'w') as f:
        f.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def compute_normal(a, b, c):
    v1 = b - a
    v2 = c - a
    normal = np.cross(v1, v2)
    norm = np.linalg.norm(normal)
    if norm > 0:
        return normal / norm
    return normal


def should_flip(vertices, face, center_of_mass):
    a = vertices[face[0]]
    b = vertices[face[1]]
    c = vertices[face[2]]
    # Normal
    normal = compute_normal(a, b, c)

    # Triangle center
    tri_center = (a + b + c) / 3

    # Vector to the center of mass
    outward = tri_center - center_of_mass

    # Normal has to be directed from the center
    return np.dot(normal, outward) < 0


def fix_normals(vertices, faces):
    # Calculate mass center
    center = np.mean(vertices, axis=0)

    # Fix each triangle
    fixed_faces = []
    for face in faces:
        if should_flip(vertices, face, center):
            fixed_face = [face[0], face[2], face[1]]
            fixed_faces.append(fixed_face)
        else:
            fixed_faces.append(face)

    return fixed_faces


def main():
    # Read input
    input_file = "./test.off"
    vertices, faces = read_off(input_file)

    # Fix faces
    fixed_faces = fix_normals(vertices, faces)

    # Write output
    output_file = "./test_fixed.off"
    write_off(output_file, vertices, fixed_faces)


if __name__ == "__main__":
    main()