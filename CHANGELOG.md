# Changelog

## 0.2.0 — 2026-11-28

Research rounds 14–20: edited and rigged meshes, rigging, UVs and surface masks, QuadPlate and Grit.

- Recover Base Cage: *Surface edited after subdividing* with *Levels*, and *Keep edited parts* for topology edits.
- Rigged meshes: every tool keeps the Armature modifier, the parent and the vertex groups. Recover copies the weights
  exactly; Simplify, Fix Poles, Quad Caps and Remesh (QuadWild and QuadriFlow) interpolate them on the source surface.
- Simplify: *Keep joint loops* and *Joint rotation*, so game LODs of a rigged mesh keep the loops at the joints.
- Rig Hard Surface (new): armature, joint locks and rigid weights for models of rigid parts across all selected objects
  (hinges, slides, ball joints, pistons with Damped Track), *Only show the parts*, Wire objects as joint helpers, and
  a sub-panel with instructions. Smoke-tested on Blender 4.5, 5.2 and 5.3.
- UVs from Structure (new): UV map 'RQMesh UV' by cage seams (with Blender's Unwrap), straight loops, panels, or a
  shape-aware part unwrap; panel data 'rqmesh_panel' and 'rqmesh_panel_uv'; an optional variation material.
- UVs from Structure: cage seams merge flat pieces (*Merge up to*); new *Trim sheet* method with *Trim bands*, the band
  in 'rqmesh_trim_band', and a procedural trim sheet for checking.
- Surface Masks (new): 'rqmesh_wear', 'rqmesh_cavity', 'rqmesh_variance' (through the cage's levels on subdivided
  meshes), and an optional worn-paint material.
- Trim sheet: *Join strips* (adjacent strips fill taller bands). Surface Masks: 'rqmesh_exposure' (ambient
  occlusion, NumPy) and 'rqmesh_weather' (open and facing up), used by the worn-paint material.
- UVs from Structure also works on a cage with a Subdivision modifier: seams, UVs and panel data go on the cage
  (read by QuadPlate's *Seams* line source and Grit's *Seams + Sharp Edges*).
- Keep edited parts: exact on meshes subdivided with *Use Limit Surface* (Blender's default). Before, no cage vertex
  came back exactly there (median 1.6–1.9% of a cage edge off), and on Suzanne 13% fewer cage faces came back.

## 0.1.0 — 2026-11-17

First public version (formerly the internal "RQM Lab" add-on, research rounds 1–13). Extension id `rqmesh`; operator
ids `mesh.rqmesh_*`; panel *View3D › Sidebar › RQMesh*.

- Simplify by Edge Rings (presets, transitions, isolation loops around openings and selected regions).
- Fix Poles (refills, guarded isolation rings), Select Poles, Select Isolation Rings.
- Recover Base Cage (Catmull-Clark, simple, Loop, midpoint; creases and UVs), Analyze Structure.
- Quad Caps, Detect Features, Detect Symmetry, Deformation Field.
- Remesh with the optional QuadWild-BiMDF back-end; back-end manager (install from file; download in the self-hosted
  build); result becomes the active object.
- Stored attribute names renamed to `rqmesh_*` (`rqmesh_feature`, `rqmesh_field`, `rqmesh_strain`, …).
