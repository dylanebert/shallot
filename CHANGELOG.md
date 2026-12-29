# Changelog

## 0.11.3

### highlights

- fixed physics using more memory the longer a scene runs
- faster physics: a step takes 10 to 25% less time in scenes with many moving bodies, measured on an m4 max
- fixed games built with `--portable` losing their saves on every relaunch

### changes

- changed `--portable` builds to serve from one local port per executable name. if that port is taken, the game starts without its saves
- reduced cpu time for transforms and mesh tables whose values did not change
- reduced cpu time for drawing in `--portable` builds when the draws did not change
- reduced cpu time for adding components to entities

games need no changes to update from 0.11.2

## 0.11.2

### highlights

- multiplayer servers send about 35% less data, with websocket messages of 128 bytes or more now compressed
- faster physics in large scenes: the `physics` example's large world takes 15 ms a frame instead of 23 on an m4 max
- fixed 15 of the 30 templates creating projects that failed their own ci
- various bugfixes

### changes

- 0.11.2 and 0.11.1 pages and servers can connect to each other
- fixed clients falling far behind, sometimes for good, when a simulated link loses messages
- fixed a multiplayer game without `reconnectMs` throwing `WebSocket is not open` after its connection closes
- fixed session recordings that could not be replayed after the server closed the connection
- fixed changing a body's type, enabling it or changing its collision filter slowing down with the size of the world
- fixed a gpu lost while loading being reported as a plugin or pipeline failure
- changed the messages a simulated link loses for a given seed: a test that relies on one may need a new seed
- removed `shallot migrate` and `MIGRATION.md`; upgrade steps are now in these notes. to upgrade from 0.10, see the [0.11 guide](https://github.com/dylanebert/shallot/blob/v0.11.1/MIGRATION.md)

games need no changes to update from 0.11.1. to fix `bun run typecheck` in a project with svelte components, add `typescript` `^6.0.3` to its dev dependencies and a `src/vite-env.d.ts` containing `/// <reference types="vite/client" />`

## 0.11.1

### highlights

- multiplayer servers send about 40% less data, and about 70% less with the new `Game.sendInterval` at 2
- added `maxRooms` and `maxPrivateRooms` to `serveRooms`, to limit the rooms a public server opens
- various bugfixes

### changes

- added `sendInterval` to `Game`: the ticks between states sent to a client. the multiplayer example now sends 30 states a second
- added `closeCode` to `Game.onLeave`: whether a player left, lost their connection or was removed
- quick join on a server with no room left closes with `SERVER_FULL_CLOSE_CODE` (4004)
- fixed toggling one camera's `Camera.active` rebuilding the other cameras' gpu bindings and restarting their fog history
- changed new projects to run ci on linux only; add macos or windows in `.github/workflows/test.yml`
- raised the minimum bun to 1.5.0
- deploy a multiplayer game's page and server together: 0.11.0 and 0.11.1 cannot connect to each other

## 0.11.0

### highlights

- added server-authoritative multiplayer as `@dylanebert/shallot/multiplayer`: explicit replication rules, client prediction and reconciliation, and interpolated remote players
- added `serveRooms` to host many rooms of one game on one bun server, with quick join, private codes, resume, bots, a party leader and kicks
- added `shallot publish --server fly` to deploy a multiplayer game's server beside its cloudflare or itch.io client
- added `shallot share`: one temporary https link to a built multiplayer game and its server, to play it from another device
- added two multiplayer examples: `multiplayer`, a room of cubes four players grab, throw and stack, and `rooms`, a party lobby
- added `EntityPrepass` and `BaseColorPrepass`: per-pixel entity ids and unlit base color for effects to read
- changed orbit turning to a share of the viewport height. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0/MIGRATION.md#orbit-turns-by-a-share-of-the-viewport)
- removed `VignettePlugin` and `@dylanebert/shallot/vignette`; use `EffectStackPlugin`. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0/MIGRATION.md#effect-stack-replaces-vignette)

### changes

- added seeded test sessions with simulated latency and loss in `/multiplayer/testing`, and session recording with headless replay
- added network timing, traffic and recovery readings to the profiler
- added `text(byteCapacity)` component fields, snapshotted and replicated like numeric fields
- added `Camera.active` to pause a camera, and `PrepassOnly` to draw only its prepass
- added `preFixed` and `postFixed` system groups, `World.jumpToTick` and `World.discardOverstep`
- added `VisualCorrection` for render offsets that leave simulation unchanged, and `RenderTransformHistory` to read interpolated placements
- added `PointerModifiers`, `PointerMotion`, `PointerWheel` and `TouchEvent` for event-time input. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0/MIGRATION.md#manually-built-input-and-time-values)
- added orbit drag zoom, separate pan and zoom smoothing, and touch controls; `C` recenters by default in `Free` mode
- added `registerDebugChord` for f3 shortcuts
- changed hand-built `View` values and `PhaseRenderer.prepass` target layouts. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0/MIGRATION.md#renderer-bindings-and-prepass-targets)
- changed the gltf example to load each model on selection
- raised the minimum bun to 1.4.5 and the playwright peer to 1.65.1
- fixed shadows and gltf poses after `world.restore()`
- fixed blank scenes on safari when webgpu advertises timestamp queries but rejects them
- fixed mouse, wheel and touch input lost or misrouted when buttons or contacts change between frames, and slow line-mode wheel scrolling
- fixed `CharacterPlugin` slowing on walkable slopes
- fixed canvas capture when an inactive camera shares the canvas
- fixed stale attribute warnings after a mesh slot is reused

to update a 0.10 app, run `bunx shallot migrate` or read [`MIGRATION.md`](https://github.com/dylanebert/shallot/blob/v0.11.0/MIGRATION.md).

## 0.10.5

### highlights

- physics steps up to 21% faster in contact-heavy scenes: finding candidate collision pairs is 2–2.7x faster, with identical simulation results
- added `replaceImage` to update a generated image in place, keeping its id and sampler
- various bugfixes

### changes

- physics step time at 1 and 8 threads (Apple M4 Max, Node): `junkyard` 21% and 14% faster, `rain` 10% and 8%; scenes with few moving pairs, such as `joint_grid` and `many_pyramids`, are unchanged. Pair finding now walks the broad-phase trees once per step instead of twice, as Box3D does, and keeps its peak candidate memory across steps (about 6 MB for 1,000 overlapping spheres)
- `replaceImage(world, id, source, { isSrgb })` from `@dylanebert/shallot/rendering` replaces a `Blob` or decoded-source image registration; URL registrations are shared and throw. Await `prepareImages` before drawing the replacement
- fixed effect-stack LUTs drawing from a destroyed texture after their image is replaced
- fixed a chorded mouse press (left down, right down, left up, right up) leaving pointer capture on its canvas, which kept hover on and stopped focus from moving to another canvas
- `MIGRATION.md` is grouped by area, so you can skip areas you don't use

## 0.10.4

### highlights

- added support for gltf optimization extensions: `KHR_meshopt_compression`, `EXT_meshopt_compression`, `KHR_texture_basisu` and `KHR_draco_mesh_compression`
- added gltf baked animation frames
- fixed profiler reporting (e.g. tonemapping reports actual work time excluding wait)
- various bugfixes

## 0.10.3

### highlights

- added gltf loading as `@dylanebert/shallot/gltf`, replacing the deprecated `@dylanebert/shallot-gltf` package
- changed physics reference from box3d `47d7f7cc` to `3362633`, including upstream collision and solver fixes
- added `Body.safetyFactor`, `PhysicsWorldDefinition.restitutionIterations`, `PhysicsWorldDefinition.enableRestitutionPropagation` and `PhysicsWorldDefinition.isotropicInertiaTolerance`
- added `MoverJoint` and `PogoJoint`, including carried pogo impulse and velocity
- added gltf animation, skinning, morph targets, sparse accessors, core primitive topologies and `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_materials_emissive_strength` and `KHR_lights_punctual`
- added standard material normal, metallic-roughness, occlusion and emissive textures, uv selection and per-texture transforms
- added optional mesh uv1, tangent and color streams, with wasm mikktspace tangent generation
- added per-instance material data through `instanceData`, with `BaseColor` for standard materials
- added `Sleeping` on physics bodies and attached shapes, and standalone 2d hull construction and simplification
- added the remaining pinned box3d samples, including dynamic mover, to the `physics` example
- changed registered images to native-size textures with full mip chains and independent hardware samplers
- changed mesh rendering to batch occupied material and mesh rows without indirect render bundles
- changed the cli to a bundled node executable, runnable with node or bun
- various bugfixes

### changes

- removed `ImageBindings`, `imageArray` and `sampleImage`; custom materials bind individual images through the `image` binding kind
- changed `Draw.materialType` to `material`, naming the material row whose images the draw binds
- changed `MeshQuant.uvScale` to `vec2f` and added `streams`; mesh encode and decode functions use the new schema
- expanded standard material parameter rows and fragment contexts for texture roles and optional mesh streams
- restricted engine `pointLights` and `ambientOcclusion` bindings to fragments, and `meshQuant` and material layout's built-in `eids` and `globalTransforms` bindings to vertices
- removed `executeRenderBundles`; use the webgpu pass's `executeBundles` directly
- added required `HullData.edgeCosines`, `PhysicsTreeNode.proxyId` and `TransformRuntime.scaleClaims` fields for code constructing those records
- changed physics tree node indices to topology indices separate from proxy ids; saved tree images from earlier patches must be rebuilt

to update a 0.10 app, run `bunx shallot migrate` or read [`MIGRATION.md`](https://github.com/dylanebert/shallot/blob/v0.10.3/MIGRATION.md).

## 0.10.2

### highlights

- added screen-space ambient occlusion (`ambient-occlusion`)
- added camera rectangles and sampleable camera texture targets (`minimap`)
- added `isometric`, `low-res` and `snow-trails` examples
- the `physics` example now holds every registered box3d sample
- added plain-data resource recovery (`recoverResource`) and public membership observation (`World.observeMembership`)
- added physics contact and sensor reads, mass overrides, manual stepping, body queries, standalone collision and geometry functions, mesh builds and dynamic trees
- added material extension parameters, bindings and vertex functions, more texture and sampler binding options, per-row cull modes and double-sided standard materials
- various bugfixes, including late body-scale writes, query callbacks throwing, orthographic lighting, distant affine inversion, material depth passes, sprite shadows and touch buttons behind phone browser toolbars

### changes

- material texture and sampler binding kinds take options instead of names such as `"texture-2d"` and `"sampler-comparison"`
- material shaders lose the constant `color`; fragment contexts gain `prepass` and `frontFacing`, and lighting is stubbed in depth passes
- `MaterialSource.alphaKeys` becomes `pipelineKeys`; material and instance rows gain cull-mode fields
- `ViewUniforms.viewProj` and `invViewProj` become `clipFromWorld` and `worldFromClip`; `computeViewProj` becomes `computeClipFromWorld`
- view uniforms gain view and projection matrices; renderer bindings gain prepass and ambient-occlusion textures, with complete binding-budget checks
- camera producers run before `PrepareViewsSystem`, ahead of `BeginFrameSystem`
- physics mesh and height-field definitions become unions with generated forms
- cpu-only `World.tick` clears field marks on successful return; gpu worlds keep them for the next frame upload
- immediate lines sort as one item; retained gizmos draw after sorted transparency and use interpolated placement
- orbit cameras follow interpolated fixed targets
- readbacks reject after a gpu error, naming the first error that stopped the device

to update a 0.10 app, run `bunx shallot migrate` or read [`MIGRATION.md`](https://github.com/dylanebert/shallot/blob/v0.10.2/MIGRATION.md).

## 0.10.1

### highlights

- added `bunx shallot publish`, which publishes a web game to cloudflare workers or itch.io
- added camera stacking, with render layers choosing what each camera draws (`view-model`)
- added bloom and color grading, in one post-processing stack with tonemapping and vignette (`post-processing`, `bloom`, `color-grading`, `tonemapping`)
- added volumetric fog lit by the sun, spotlights and point lights (`volumetric-fog`)
- added mobile support: touch input, and touch controls in `first-person` and `interact`
- new projects typecheck in their ci
- various bugfixes, including ios rendering, safari startup stalls and desktop builds

### changes

- a camera without a canvas or texture draws on the first canvas, where 0.10 drew nothing; `attachCanvas` joins the same draw order
- `PointLightGpu` and `meshInstanceTable` gain render-layer fields
- `captureFrame` accepts any canvas size; `Capture.identity` no longer has `deviceScale`
- `world.add` on a component the entity already has replaces its values, resetting omitted fields to defaults; 0.10 kept them and warned
- web builds default to `base: "./"`; an app that routes nested urls through the history api sets `base: "/"`
- agx tonemapping colors change
- the optional playwright peer requires `^1.64.1`
- `@dylanebert/shallot/vignette` and `VignettePlugin` are deprecated in favor of `@dylanebert/shallot/effect-stack` and `EffectStackPlugin`, and are removed in 0.11

to update a 0.10 app, run `bunx shallot migrate` or read [`MIGRATION.md`](https://github.com/dylanebert/shallot/blob/v0.10.1/MIGRATION.md).

## 0.10.0

a foundational reset. 0.10 rebuilds shallot so everything can be run and checked from a terminal: no display, software gpu, ci, etc. this makes the engine far more testable, and lays the groundwork for multiplayer support.

### highlights

- **composable layers.** core, standard and optional extras, with cleaner separation between modules
- **headless.** cpu-only worlds, and software webgpu through dawn, for servers, tests and ci
- **independent worlds.** one page or process can run several ecs worlds
- **box3d physics.** deterministic port of box3d, with heavy lifting in multithreaded wasm
- **rendering rework.** masked and blended materials, sorted transparency, more cameras, infinite reverse-z depth, and more
- **simulation control.** fixed ticks apart from frame pacing, input addressed by tick, and snapshot and restore, so a run can be stepped as data
- **discoverable cli.** command-line interface lists every command and example, copies any example as a project, and prints its agent skill and migration guide

### removed

- `.scene` files, document model, editor mode, audio graph, tweens and sequences

### factored out to optional plugins

- gltf loading is [`@dylanebert/shallot-gltf`](https://www.npmjs.com/package/@dylanebert/shallot-gltf) (experimental, incomplete conformance)
- avbd physics (reworked gpu physics coming soon as an optional plugin. box3d physics recommended in most cases)

to port a 0.9.5 app, run `bunx shallot migrate` or read [`MIGRATION.md`](https://github.com/dylanebert/shallot/blob/v0.10.0/MIGRATION.md). earlier history is at [`archive/changelog-pre-0.10`](https://github.com/dylanebert/shallot/tree/archive/changelog-pre-0.10).
