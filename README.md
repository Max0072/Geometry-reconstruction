# Geometry Reconstruction

Implementations of classical surface reconstruction algorithms from point clouds.

## Algorithms

### 2D Crust
Reconstructs a 2D curve from scattered sample points using the [Crust algorithm](https://dl.acm.org/doi/10.1145/276884.276891) (Amenta et al., 1998).

**How it works:**
1. Compute Delaunay triangulation of input points via paraboloid lifting
2. Extract Voronoi vertices as circumcenters of Delaunay triangles
3. Build a new Delaunay triangulation over original + Voronoi points
4. Keep only edges connecting original points — these form the reconstructed curve

### 3D Cocone
Reconstructs a 3D surface from a point cloud using the [Cocone algorithm](https://dl.acm.org/doi/10.1145/304012.304028) (Amenta et al., 1999).

**How it works:**
1. Lift points to a 4D paraboloid to compute 3D Delaunay triangulation via convex hull
2. Compute circumspheres and poles for each vertex
3. Estimate vertex normals from pole directions
4. Filter triangles using the cocone intersection test (angle threshold `π/8`)
5. Output valid triangles in OFF format

### Fix Normals
Post-processing utility that corrects face orientations in a mesh using a center-of-mass heuristic — ensures all normals point outward. Works well on convex shapes.

## Structure

```
.
├── 2d_crust/
│   ├── 2d_crust.py      # Crust algorithm + matplotlib visualization
│   └── points.txt       # Sample 2D point cloud
├── 3d_crust/
│   ├── 3d_crust.py      # Cocone algorithm, outputs test.off
│   └── bunny.xyz        # Stanford Bunny point cloud (~35k points)
└── fix_normals/
    └── fix_normals.py   # Normal orientation correction, outputs test_fixed.off
```

## Usage

### 2D Crust

```bash
cd 2d_crust
python 2d_crust.py
```

Reads `points.txt`, reconstructs the curve, and displays it with matplotlib.

### 3D Cocone

```bash
cd 3d_crust
python 3d_crust.py
```

Reads `bunny.xyz`, runs the Cocone algorithm, writes the result to `test.off`.

### Fix Normals

```bash
cd fix_normals
python fix_normals.py
```

Reads `test.off`, corrects face orientations, writes `test_fixed.off`.

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** `numpy`, `scipy`, `matplotlib`, `pyhull`
