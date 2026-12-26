# Changelog

## 0.11.0-next.5

### highlights

- added `shallot share`: one temporary https link to a built multiplayer game and its server, to play it from another device
- added `markTeleported` and `Teleported` in `/multiplayer`: clients show a moved entity at its new place at once instead of sliding it there
- changed the multiplayer example's grab to hold a cube by a free joint at the grabbed point; fallen cubes and players return, and simulated latency starts at zero
- changed `shallot publish --server fly` to give a new app a `shared-cpu-4x` machine with 1 gb, about $0.0122 per hour while running, and to keep the size of an existing one. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.5/MIGRATION.md#fly-publish-keeps-the-machines-size)
- removed `VignettePlugin` and `@dylanebert/shallot/vignette`, deprecated in favor of `EffectStackPlugin` and `@dylanebert/shallot/effect-stack`. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.5/MIGRATION.md#effect-stack-replaces-vignette)

### changes

- multiplayer servers use about 45% less cpu in the multiplayer example with four players; the bytes sent are unchanged
- fixed a joining client drawing the scene misplaced, or sliding into place, at its first server state
- fixed the multiplayer example stopping for a player who joins while a cube is held
- fixed `world.restore()` dropping `RenderTransformHistory`, which prediction does on every confirmation; enrollment stays and its samples are cleared

## 0.11.0-next.4

### highlights

- changed the multiplayer example to a room of cubes four players grab, throw, set down and stack
- added `Camera.active`: 0 omits a camera from rendering and leaves its target untouched
- added `PrepassOnly`: a standard camera holding it keeps its requested prepass and omits the opaque, background and blended draws of its main pass

### changes

- changed the rooms example to publish with `shallot publish --server fly`
- added `join` to `createSession`'s session in `/multiplayer/testing`, connecting a client after startup; a World disposed outside `Peer.dispose` now fails `advance` and `dispose`
- fixed multiplayer prediction turning a client's own local bodies kinematic and holding them at past poses during replay
- fixed `CharacterPlugin` slowing on walkable slopes; horizontal speed now holds up, down and across their edges
- fixed line- and page-mode wheel events moving a few pixels a notch
- fixed canvas capture when an inactive camera shares the canvas

## 0.11.0-next.3

### highlights

- added `BaseColorPrepass`: a camera holding it gets `view.baseColor`, a `BASE_COLOR_FORMAT` (`rgba8unorm-srgb`) prepass target holding each pixel's material base color before lighting, written by every draw that writes prepass depth, for `StandardMaterial` with its textures and for custom `MaterialPlugin` types
- changed `PhaseRenderer.prepass` target layouts to place a base color target, when set, after normals and before entities, and a hand-built `View` to supply `baseColor`. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.3/MIGRATION.md#renderer-bindings-and-prepass-targets)

## 0.11.0-next.2

### highlights

- added `EntityPrepass`: a camera holding it gets `view.entities`, an `ENTITY_FORMAT` (`r32uint`) prepass target naming the entity drawn at each pixel
- added `serveRooms` to host independent rooms of one game on one Bun server, with quick join, private codes, a public room listing, held-seat resume, bots, a party leader and kicks
- changed `shallot publish --server fly` to keep server records on one persistent volume. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.2/MIGRATION.md#fly-publish-requires-a-persistent-volume)

### changes

- added a rooms example: a party lobby with fixed seats, bots, private codes and resume
- added `Game.onAuth` for game-authored admission; seats stay reserved while it runs, and its refusals reach the client verbatim
- added `RoomBots`, `RoomModeration`, `RoomLeader`, `RoomBot`, `ThinClient`, `ClientId` and `PlayerId`, and `local(game, { rooms: true })` for rooms over local links without a socket
- added `ServerSession.server.sendMessage` for one-off server messages to one client or all, delivered on its live stream
- changed `ServerSession.server.disconnect` to take a `ClientId`. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.2/MIGRATION.md#multiplayer)
- added `text(byteCapacity)` component fields holding bounded UTF-8, snapshotted and replicated like numeric fields, with `encodeText`, `readText` and `writeText`; operations can carry text
- changed `serveGame` and `serveRooms` to refuse malformed, oversized and excess client messages at the connection, and to close a seat 30 s behind in confirmed replication; clients send upstream at most once per tick
- added Fly publish safeguards: a project lock against overlapping deploys, retries bounded to the original storage, checks that the Machine runs the release image and the rooms listing answers, and a report of excess resources with their cost
- fixed `readRenderGlobalTransform` returning the latest fixed-tick placement for an entity without render history, instead of the interpolated placement the GPU draws; such an entity is enrolled on its first read
- fixed Add-mode meshes' render history not being leased with the other blended modes
- fixed stale attribute warnings after a mesh slot is reused
- changed the glTF example to open on BrainStem and load each model on selection
- raised the minimum Bun to 1.4.5 and the Playwright peer to 1.65.1

## 0.11.0-next.1

### highlights

- added server-authoritative multiplayer with explicit replication rules, client prediction and reconciliation, and remote pose interpolation
- added `shallot publish --server fly` to deploy a Bun WebSocket server alongside a Cloudflare or itch.io client
- changed orbit turning to use a share of the viewport height; C recenters by default in `Free` mode when not flying. see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.1/MIGRATION.md#orbit-turns-by-a-share-of-the-viewport)

### changes

- added `Game`, `local`, `client`, `server`, `ClientOf` and `ServerSession` to compose local, client and server roles from one game description
- added `Replicate`, `MultiplayerPlugin`, `ReplicationSender` and `ReplicationReceiver` for acknowledged delta replication, with `ReplicationRules`, `ReplicationSchema`, `ReplicatedRows`, `ReplicationMessageKind` and `ReplicationConfirmation`
- added `IntentSender`, `IntentReceiver`, `IntentMessageKind`, `TickInput`, `InputRecord`, `OperationRecord`, `IntentRecord` and `AcceptedIntent` for tick-addressed inputs and operations
- added `ClientPrediction`, `PredictionPlugin`, `PredictionTarget`, `PredictionMotion`, `FixedOutputs` and `contactOutputKey` for replay and reconciliation, and `ClientInterpolation`, `InterpolationPlugin` and `InterpolationTarget` for remote presentation
- added `Connection`, `WebSocketConnection`, `ServerWebSocketConnection`, `serveWebSocket` and `serveGame` for binary WebSocket play
- added `seededLink`, `LinkFaults`, `createSession`, `PeerProxy` and `StreamFaults` for seeded test sessions over simulated links or loopback sockets with directional faults
- added `sessionRecording`, `replaySession`, `SessionRecording`, `RecordingCall` and `RecordingOptions` for session capture and headless replay
- added network timing, traffic and recovery readings to the profiler, and loading-screen guidance for unanswered local and remote server connections
- added a multiplayer example and local or remote modes to first-person; standardized example entry points, loading screens and project configs
- added optional orbit mouse-drag zoom, press-latched modifier swapping for orbit and pan, independent pan and zoom smoothing, and controls for pinch scaling, touch resume and wheel input during drags
- fixed mouse, wheel and touch navigation losing or misrouting motion when buttons or contacts change between frames; fixed injected presses not focusing the viewport and orbit drags on texture targets not turning
- fixed blank scenes on Safari when WebGPU advertises timestamp queries but rejects writes or resolves; the profiler probes both paths before using GPU spans
- added `registerDebugChord` for F3 shortcuts without toggling the profiler or forwarding the chord to game input
- added presentation-only component recovery via `component(..., { presentation: true })` and `VisualCorrection` for render offsets that do not change fixed placement
- added `RenderTransformHistory`, `RenderTransformHistoryPlugin`, `retainRenderTransformHistory` and `observeRenderTransformHistory` to enroll render-history readers, `composeRenderGlobalTransform` to read corrected placement, and `GlobalTransformHistoryStartSystem` and `PrepareGlobalTransformHistorySystem` for ordering render history
- fixed steady glTF deformation cull-bound allocations and physics tick allocations after restore; `getAngularVelocity` accepts an optional caller-owned output
- added `preFixed` and `postFixed` system groups, `World.jumpToTick`, `World.discardOverstep` and `Time.fixedTickRevision`; `preFixed` can restore and replay before paced ticks
- added `PointerModifiers`, `PointerMotion`, `PointerWheel` and `TouchEvent` for event-time input; see [MIGRATION.md](https://github.com/dylanebert/shallot/blob/v0.11.0-next.1/MIGRATION.md#manually-built-input-and-time-values) for fixtures and adapters

## 0.11.0-next.0

### highlights

- a rendered World restores cleanly: shadows and glTF poses follow `world.restore()`

### changes

- fixed directional, point and spot shadows going missing after `world.restore()` to a snapshot taken before their cameras were created, with a "combo view(s) missing" warning
- fixed a glTF scene's morph weights and joint poses keeping their later values after `world.restore()`
- `cameraView(world, eid)` from `@dylanebert/shallot/rendering` returns a camera's `View` while its entity is live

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
