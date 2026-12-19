---
trigger: glob
glob: "frontend/**/*"
---

# Frontend WebGL Rules

- **Zero-Build ESM:** Load `three`, `OrbitControls`, and `GLTFLoader` exclusively via ES module CDN `<script type="importmap">` / imports. No npm, Node, or bundler.
- **Clipping Planes:** Enable `renderer.localClippingEnabled = true` and apply shared X/Y/Z `THREE.Plane` instances to loaded mesh materials for live cross-section slicing.
- **Progressive LOD:** Swap `lod_low.glb` -> `lod_medium.glb` -> `lod_high.glb` in place without resetting camera position, target, or orbit controls state.
- **Required Panels:** Dark-themed single-page UI containing Convert Tab, Scene Outliner (`segments.json` visibility/focus), X/Y/Z Clipping Sliders, Raycaster 3D Tape Measure (two-point Euclidean distance), and QA Compare Tab (`deviation_heatmap.glb` + `qa_report.json` metrics).
- **Telemetry:** Consume backend WebSocket progress updates (`stage`, `pct`, `ram_mb`) and handle reconnect/close states cleanly.
