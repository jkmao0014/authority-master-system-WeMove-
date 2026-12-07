# Fixed wemove physics snapshot

Imported byte-for-byte from wemove-platform 0.5.0 for the original project's 12 registered block models. Engine files retain their upstream contents and notices. `manifest.json` pins the original worker, compiled core, embedded Rapier runtime, catalog and collision meshes. Runtime verifies the manifest and all listed bytes; `.gitattributes` preserves these bytes across Windows Git checkouts.

`scripts/lib/platform-simulation.mjs` is the unified project entry. Its passive observation adapter does not edit these files or set rigid-body state after initialization. The original worker remains available here for independent parity testing.

The platform source checkout is required only to import a new version or run upstream parity acceptance. Normal CLI and web simulations use this local snapshot. Upstream updates require explicit re-verification and a new snapshot version; they do not silently change previous experiments.

Only registered catalog meshes are included. The remaining platform UI, database, robotics services and unused model meshes are not part of this physics snapshot.
