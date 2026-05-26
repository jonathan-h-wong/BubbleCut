"""
glb_tet_mesh.py
---------------
Loads a .glb asset, runs fTetWild tet meshing on its surface geometry,
extracts the tet surface, and writes outputs ready for Blender texture baking.

Usage:
    python glb_tet_mesh.py <input.glb> [--edge-length 0.05] [--quality 10] [--out-dir .]

Outputs:
    <out_dir>/<stem>_tet_surface.obj   — new surface mesh (import into Blender)
    <out_dir>/<stem>_original.glb      — original mesh with textures (import into Blender)
    <out_dir>/<stem>_verts.npy         — tet vertex array
    <out_dir>/<stem>_tets.npy          — tet cell array
    <out_dir>/<stem>_texture.png       — extracted base-color texture (for reference)

Blender workflow (see bottom of this file for printed reminder):
    1. Import <stem>_original.glb  (File → Import → glTF 2.0)
    2. Import <stem>_tet_surface.obj (File → Import → Wavefront OBJ)
    3. Unwrap new mesh (Edit Mode → U → Smart UV Project)
    4. Bake: select new mesh, shift-select original, Bake → Diffuse → Selected to Active
"""

import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
import wildmeshing as wm


# ---------------------------------------------------------------------------
# Mesh loading
# ---------------------------------------------------------------------------

def load_glb(path: Path) -> trimesh.Trimesh:
    """
    Load a .glb file and return a single merged Trimesh.
    If the file contains a Scene with multiple geometries, they are concatenated.
    """
    scene_or_mesh = trimesh.load(str(path))
    if isinstance(scene_or_mesh, trimesh.Scene):
        meshes = list(scene_or_mesh.geometry.values())
        if len(meshes) == 1:
            mesh = meshes[0]
        else:
            mesh = trimesh.util.concatenate(meshes)
            print(f"  Merged {len(meshes)} geometry objects into one mesh.")
    else:
        mesh = scene_or_mesh
    return mesh


def extract_texture(path: Path, out_dir: Path, stem: str) -> Path | None:
    """
    Extract the base-color (albedo) texture from the first geometry in the glb.
    Returns the saved texture path or None.
    """
    scene_or_mesh = trimesh.load(str(path))
    geoms = (
        list(scene_or_mesh.geometry.values())
        if isinstance(scene_or_mesh, trimesh.Scene)
        else [scene_or_mesh]
    )
    for geom in geoms:
        if isinstance(geom.visual, trimesh.visual.texture.TextureVisuals):
            mat = geom.visual.material
            img = None
            if hasattr(mat, "baseColorTexture") and mat.baseColorTexture is not None:
                img = mat.baseColorTexture
            elif hasattr(mat, "image") and mat.image is not None:
                img = mat.image
            if img is not None:
                tex_path = out_dir / f"{stem}_texture.png"
                img.save(str(tex_path))
                print(f"  Saved base-color texture : {tex_path}  ({img.size[0]}×{img.size[1]})")
                return tex_path
    print("  No base-color texture found in glb.")
    return None


# ---------------------------------------------------------------------------
# Mesh repair
# ---------------------------------------------------------------------------

def repair_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Attempt basic repairs to improve watertightness before tet meshing.
    fTetWild is robust to imperfect meshes, but cleaner input helps.
    """
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)
    return mesh


# ---------------------------------------------------------------------------
# Tet meshing
# ---------------------------------------------------------------------------

def run_tet_meshing(mesh: trimesh.Trimesh, edge_length_r: float, stop_quality: float):
    """
    Run fTetWild on the given mesh surface.
    Returns (tet_verts, tet_cells) as numpy arrays.
    """
    verts = np.array(mesh.vertices, dtype=np.float64)
    faces = np.array(mesh.faces, dtype=np.int32)

    print(f"\n  Input surface : {len(verts):,} vertices, {len(faces):,} faces")
    print(f"  edge_length_r : {edge_length_r}  (rel. to bbox diagonal)")
    print(f"  stop_quality  : {stop_quality}")

    tetra = wm.Tetrahedralizer(
        stop_quality=stop_quality,
        edge_length_r=edge_length_r,
    )
    tetra.set_mesh(verts, faces)
    tetra.tetrahedralize()

    tet_verts, tet_cells, _ = tetra.get_tet_mesh()
    return np.array(tet_verts), np.array(tet_cells)


# ---------------------------------------------------------------------------
# Surface extraction
# ---------------------------------------------------------------------------

def extract_surface(verts: np.ndarray, tets: np.ndarray):
    """
    Extract boundary (surface) triangles from a tet mesh.
    A triangular face is on the surface iff it belongs to exactly one tet.
    Returns (surface_verts, surface_faces) with compact vertex indexing.
    """
    face_count = defaultdict(list)
    tet_face_indices = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]

    for tet in tets:
        for fi in tet_face_indices:
            key = tuple(sorted(tet[list(fi)]))
            face_count[key].append(tet[list(fi)])

    surface_faces = np.array(
        [winding[0] for winding in face_count.values() if len(winding) == 1],
        dtype=np.int32,
    )

    used = np.unique(surface_faces)
    remap = np.zeros(len(verts), dtype=np.int32)
    remap[used] = np.arange(len(used))
    return verts[used], remap[surface_faces]


# ---------------------------------------------------------------------------
# OBJ export
# ---------------------------------------------------------------------------

def save_obj(filepath: Path, verts: np.ndarray, faces: np.ndarray, comment: str = ""):
    with open(str(filepath), "w") as f:
        if comment:
            f.write(f"# {comment}\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def print_stats(verts: np.ndarray, tets: np.ndarray):
    edge_pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    lengths = np.concatenate([
        np.linalg.norm(verts[tets[:, i]] - verts[tets[:, j]], axis=1)
        for i, j in edge_pairs
    ])
    print(f"\n  Tet mesh stats:")
    print(f"    Vertices : {len(verts):>8,}")
    print(f"    Tets     : {len(tets):>8,}")
    print(f"    Edge len — mean: {lengths.mean():.4f}  "
          f"min: {lengths.min():.4f}  "
          f"max: {lengths.max():.4f}  "
          f"std: {lengths.std():.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Tet-mesh a .glb asset with fTetWild.")
    parser.add_argument("input", type=Path, help="Input .glb file")
    parser.add_argument(
        "--edge-length", type=float, default=0.05,
        help="Target edge length relative to bbox diagonal (default: 0.05 = fine)"
    )
    parser.add_argument(
        "--quality", type=float, default=10,
        help="fTetWild stop_quality — min dihedral angle target (default: 10)"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output directory (default: same directory as input file)"
    )
    args = parser.parse_args()

    glb_path: Path = args.input.resolve()
    if not glb_path.exists():
        print(f"Error: file not found: {glb_path}", file=sys.stderr)
        sys.exit(1)

    out_dir: Path = (args.out_dir or glb_path.parent).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = glb_path.stem

    print(f"\n{'='*60}")
    print(f"  Input  : {glb_path}")
    print(f"  OutDir : {out_dir}")
    print(f"{'='*60}")

    # --- Load ---
    print("\n[1/5] Loading mesh ...")
    mesh = load_glb(glb_path)
    print(f"  Loaded: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")
    print(f"  Watertight: {mesh.is_watertight}")

    # --- Extract texture ---
    print("\n[2/5] Extracting texture ...")
    extract_texture(glb_path, out_dir, stem)

    # --- Copy original glb for Blender ---
    orig_glb_out = out_dir / f"{stem}_original.glb"
    if glb_path != orig_glb_out:
        shutil.copy2(str(glb_path), str(orig_glb_out))
    print(f"  Original glb   : {orig_glb_out}")

    # --- Repair ---
    print("\n[3/5] Repairing mesh ...")
    mesh = repair_mesh(mesh)
    print(f"  After repair — watertight: {mesh.is_watertight}")

    # --- Tet mesh ---
    print("\n[4/5] Running fTetWild tet meshing ...")
    tet_verts, tet_cells = run_tet_meshing(mesh, args.edge_length, args.quality)
    print_stats(tet_verts, tet_cells)

    # --- Save numpy ---
    verts_path = out_dir / f"{stem}_verts.npy"
    tets_path  = out_dir / f"{stem}_tets.npy"
    np.save(str(verts_path), tet_verts)
    np.save(str(tets_path),  tet_cells)
    print(f"\n  Saved numpy arrays: {verts_path.name}, {tets_path.name}")

    # --- Extract & save surface ---
    print("\n[5/5] Extracting tet surface and saving OBJ ...")
    surf_verts, surf_faces = extract_surface(tet_verts, tet_cells)
    obj_path = out_dir / f"{stem}_tet_surface.obj"
    save_obj(obj_path, surf_verts, surf_faces,
             comment=f"Tet surface of {glb_path.name} (edge_length_r={args.edge_length})")
    print(f"  Tet surface OBJ: {obj_path}  "
          f"({len(surf_verts):,} verts, {len(surf_faces):,} tris)")

    # --- Blender reminder ---
    print(f"""
{'='*60}
  Done! Blender texture-baking workflow:
{'='*60}
  1. File → Import → glTF 2.0  →  {orig_glb_out.name}
     (brings in original mesh with PBR materials & textures)

  2. File → Import → Wavefront OBJ  →  {obj_path.name}
     (brings in the new tet surface geometry)

  3. Select new mesh → Edit Mode → U → Smart UV Project → OK

  4. In Shader Editor (new mesh): add Image Texture node,
     create a new blank image (e.g. 2048×2048), leave it SELECTED.

  5. In Properties → Render (Cycles) → Bake:
       Bake Type     : Diffuse
       Influence     : uncheck Direct + Indirect, keep Color
       Selected to Active: ✓
       Extrusion     : ~0.05  (tune if black patches appear)
     Click Bake.

  6. Image Editor → Image → Save As  →  {stem}_baked.png

  Repeat step 5 for Roughness / Normal / Metallic as needed.
{'='*60}
""")


if __name__ == "__main__":
    main()
