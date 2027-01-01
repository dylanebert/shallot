# Contributing

For modifying the engine; for using it, see the [README](README.md). API contracts live in JSDoc. This guide holds the rules the code, CLI and checks don't explain.

## Where to look

Every change reads Making a change, Layout, Code and Tests, then the section for what it changes:

| Changing | Read |
|---|---|
| Engine storage, scheduling or the GPU boundary | Runtime |
| Rendering | Rendering |
| Physics | Physics |
| Audio | Audio |
| Multiplayer | Multiplayer |
| Tests or CI | Tests; CI and hosts |
| An example | Examples, and its domain's section |
| The CLI, packaging or a release | Commands; Dependencies and releases |

## Commands

### Setup

Run `bun install` in the checkout, then:

```sh
bun run build                    # engine artifacts
cargo fetch --locked             # before the Node or Cargo tier: Cargo-backed tests use locked, fetched crates
bunx playwright install --with-deps chromium webkit # before browser tests
bun scripts/publish-butler.ts    # before the publish tests
```

Only `scripts/lavapipe.sh` needs Docker, running amd64 containers natively or under Rosetta as hosted Ubuntu does. On a Mac it selects a Colima profile named `hostedx86`, created with `--vz-rosetta`.

### Running commands

- A `shallot` command does only what Shallot knows: it may invoke project commands, but never owns processes Vite, Bun or Playwright own
- Web runs through the project's Vite scripts (`bun run dev`, `bun run build`, `bun run preview`). `bunx shallot share` builds a multiplayer project at the origin root and prints one temporary public HTTPS link for device testing. Native dev and build add the shell, and native preview launches the existing build; all three take a native target
- `shallot dev --headless [dir]` runs `src/main.ts` from source under Bun, not through Vite, and has no build or preview
- A custom multiplayer `server.ts` can support `share` by accepting `--host 127.0.0.1 --port 0` and writing `Shallot server listening on port <port>` to stdout after binding. The client reads `VITE_SHALLOT_SERVER=/` as a same-origin WebSocket endpoint. Room reservations use the same origin at `/rooms`.
- In the engine checkout, `bun run build` refreshes committed crate artifacts only when their input stamps are stale; running a crate build script directly forces regeneration
- Package scripts are lifecycle hooks, the engine build, or:
  - an app's `dev`, `build` and `preview`, calling Vite
  - `lint` and `format`, where the project has them
  - `typecheck`, only for `svelte-check`
- Every command runs by its native verb: `bun test` for cheap and GPU files, `bun test ./<file>` for Node and oracle files, `bunx playwright test` for browser subjects, and `bun check`, `bun <file>` and `bunx shallot`
- A project that adopts the engine's timeouts, as the engine does, defines one `test` running `bun test` with `--timeout` set to `BUDGET.cheap`, run as `bun run test`

```bash
bun run build
bun check                       # or bun check <changed source paths>
bun test src/core/input/devices.test.ts # selected cheap subject
bun test src/core/mesh/mesh.gpu.test.ts # selected GPU subject
cargo fmt --check
cargo test -p shallot-physics
bunx playwright test -c examples/minimal # selected browser subject
sh scripts/browser.sh           # every browser subject
bun run test --todo             # quarantined claims
bun run format                  # biome
```

## Making a change

- Iterate on selected files or subjects on this host. Run `scripts/lavapipe.sh` where a rule or a failure names it
- [AGENTS.md](AGENTS.md) owns the pre-land check, run once before landing. Its cheap tier runs at `CEILING.cheap`, so a busy host cannot fail it; `bun run test` holds the speed budget
- Existing import debts leave with their migrations; no new exception becomes a todo

### Using the package locally

- Released: `bun add @dylanebert/shallot`
- Staged: `bun pm pack` here, then `bun add --no-save <tarball>` in the project. Add `--dev` for dev dependencies, or the overlay silently targets the wrong section
- Live: `bun run prepare`, then `bun link` here. In the consumer, use a published Shallot dependency range, run `bun install`, then `bun link @dylanebert/shallot`. A created scaffold may pin an unpublished version; replace it before installing
- The `shallot` bin runs `dist/cli/shallot.js`, not the TypeScript source; `bun run prepare` rebuilds it after CLI source changes
- `./testing` and `./vite` source edits are live under a link; `bun run prepare` refreshes their declarations
- `bun install` restores the manifest pin only if its range resolves on npm: an unpublished `^0.10.0` neither restores nor matches `0.10.0-next.1`, so staged overlays and restores use a published range

## Layout

Layers run from `engine` outward through `core`, `standard` and `extras`. Dependencies point inward, and each layer outward makes more choices a game can replace.

- An extra is either a mechanism that carries no game's choices, that the field's engines ship in-engine or as official add-ons, and that a game cannot write well over public seams; or a mechanism whose conformance to an open standard the engine guarantees, as `bevy_gltf` is a Bevy crate
- A game's choices, what the player may do and how it feels, live in the game: an example writes its own gameplay over published mechanisms
- Each module owns one useful responsibility completely; split, fix or remove one that doesn't
- Engine owns domain-free storage and scheduling; it neither imports nor names placement code
- A helper named for one domain lives with that domain, not in engine/utils
- A module registering systems or resources defines a plugin; others export data and functions
- A module's extra plugins are its optional parts; a part with its own responsibility is its own module
- Layer indexes re-export their modules, the root barrel re-exports every game layer, `standard/index.ts` sets the default plugins, and `package.json` declares public subpaths
- Provider-specific observation belongs in optional application integrations, outside Shallot
- `src/extras/multiplayer` is the optional multiplayer extra (`/multiplayer`); its Bun server transport is `/multiplayer/bun`
- Shared code names no browser types; `bun check` checks the game exports without them in `tsconfig.game.json`. Import `/dom` explicitly for browser-page features
- In a platform-aware module, select `host.headless.ts` with `bun` and `host.web.ts` with `default` under a role-named `#` entry in package `imports`

### Core and standard

- Modules are named for what they own, not their technique
- Core and standard use the same noun and matching subpaths, such as `core/rendering` at `/rendering` and `standard/rendering` at `/standard/rendering`

## Runtime

### World and device

- CPU-only compositions build and step without a WebGPU backend; [Plugin.gpu and AppConfig.device](src/engine/app/index.ts) declare device needs
- Native GPU apps require an identified hardware adapter before plugin preparation; `SHALLOT_ALLOW_SOFTWARE_GPU=1` at launch permits deliberate software use. Browser and headless apps have no such requirement
- Headless GPU apps install the optional `webgpu` peer. The headless CLI calls `setupGlobals` before loading the game; direct Bun or Node tooling can call it from `@dylanebert/shallot/webgpu`. Browser GPU apps use the host's WebGPU
- `native/dawn` builds Dawn's Node addon at the revision of the `webgpu` peer, for native targets: `bun native/dawn/build.ts` on a host with CMake, Ninja, Go and Python 3. `create(["thread=render"])` runs Dawn behind `dawn_wire` on a render thread, and `create([])` runs it inline. No package or CI job uses the addon yet; its oracle is `bun test ./native/dawn/dawn.oracle.ts`
- The package's `#platform` import selects headless under Bun and web by default. Headless frames use timers without a refresh-rate cap
- Each app owns its world storage and allocations; disposing one releases its resources, not the device or a sibling's data
- Builds serialize registration and warm-up; completed apps coexist
- Components declare fields, not storage or GPU residency
- Component columns are eid-indexed: even a one-holder component on a high eid costs its row bytes per eid
- A live page re-evaluates only a module Vite hot-updates in place, such as one only a Svelte component imports; an edit reaching the entry reloads the page
- Field changes are frame-scoped: every consuming table reads them at upload before they clear, and later writes reach the next frame. Without a GPU, field marks clear when a tick completes successfully, as after a CPU-only step; a GPU world keeps them for its next frame upload
- Plugin state lives in `world.resource`, never module globals
- GPU allocations go through `world.gpu`, whose context and TypeGPU root own buffers and textures; other GPU allocations register with `world.own`, other cleanup with `world.onDispose`
- Field, resource and GPU access resolves through the World passed to the callback

### Frame schedule

- On web, `runApp` is clocked by `requestAnimationFrame` alone and requests the next callback before GPU work. A step's delta is the difference between rAF timestamps, never `now()`, whose CPU-sampled deltas jitter motion
- Simulation runs fixed 60 Hz ticks from an accumulator, at most four a step, and rendering interpolates by `fixedAlpha`. The rate is one constant; changing it rewrites tick-count tests, tuning and replays
- `InputPlugin` owns `Devices` and their frame reset. It selects the browser producer on web through package `imports`; Bun has no host producer
- Input is sampled once per callback into tick-addressed records, while camera look applies per frame. Fixed systems read tick records, never devices, and an instantaneous action stays latched until a tick consumes it
- A callback is skipped only while six frames are pending: Chrome's rAF throttle can engage too late to bound queued GPU work, and a web callback cannot block like a native frame-latency cap
- No callback is skipped for landing early: a skipped refresh shows one image twice

### Transform

- `TransformPlugin` (`core/transform`) owns authored `Transform`, derived `GlobalTransform`, fixed-tick derivation and boundaries, discontinuities and placement recovery
- `GlobalTransform` is derived world placement, never authored
- Gameplay and physics read its fixed-tick columns; rendering owns `globalTransformTable(world)` in `core/rendering`, its GPU history and interpolation
- A placement producer (`Transform`, or a domain's body, skeleton or attachment) adds `GlobalTransform` when missing and never removes it on detachment
- Physics publishes a body's pose to both `Transform` and `GlobalTransform`, and its linear velocity to `GlobalTransform`; scale still derives from `Transform` and scales the body's shapes and rendered mesh alike
- A shape attached to another bound body inherits that body's `GlobalTransform`, including scale and discontinuities, until detached
- Producers write world storage, never the interpolated output; readers never treat `Transform` as the shared world-space result
- Hierarchy belongs to the domain deriving placement. A general attachment relation enters core only when two examples need the same one

### GPU tables

- GPU consumers bind tables, not authoring fields
- A table has one TypeGPU struct per row, shaped by access, update frequency and lifetime; a pass needing fewer fields reads a narrower table, not a second engine-wide layout
- Draws and dispatches read compact active-row or instance lists, never the sparse eid range; eid-based lookups opt into the uploaded map
- Fill is bulk: bound columns, byte ranges or compute, never a per-row JavaScript callback
- Uploads preserve command order across buffer growth. Outside draw, queue writes and immediate growth submissions follow program order; during draw, distinct staging ranges preserve encoded observations on the World's lazy frame encoder
- All draw work shares the World's lazy frame encoder and one submission, whose fence `runApp` waits on
- On a propagated draw error, system draw commands are discarded; only engine copies replay, in their own fenced submission
- GPU table shader arrays are runtime-sized
- Fixed writes precede head-of-draw upload and GPU passes, including writes from exact ticks before a frame
- TypeGPU is the engine and extension GPU language; raw WGSL uses its escape hatch
- Pipelines are created in a plugin's `initialize` or `warm` and registered with `precompile`, so they compile under the loading screen:
  - Each pipeline created synchronously through `world.gpu.device` after the drain logs one warning in every build, naming the pipeline, its owner and this rule; browser subjects install `pipelineWarnings` from `@dylanebert/shallot/testing` to fail on it
  - Callers creating pipelines on a raw or externally retained device own their preparation
  - Compiled pipelines are never shared across worlds; a device that a device-loss test destroys is prepared during that compile step

### GPU floor

- Browser source uses ES2022 built-ins within Chrome 113's WebGPU floor; host tooling and tests may use ESNext
- Shallot's engine and packages stay within WebGPU's default limits, including eight storage-buffer bindings per shader stage
- Device acquisition uses the enabled plugins' declared requirements, never adapter maxima
- A floor-device proof requests only the composition's required features, with no `requiredLimits`, builds and draws the covered pipeline families and examples, and records the adapter identity, granted features and limits
- A layout repair preserves precision and capacity, and reports uploads, passes and dispatches on named hardware

### Readback

- Steady play reads nothing back automatically. An asynchronous GPU result enters simulation only as an accepted record with an assigned tick, never by completion timing alone
- GPU work sizes later GPU work through indirect arguments; diagnostics clamp safely without CPU observation and are read only on request
- Shipped shaders never use TypeGPU's shader `console.log`
- A fixed consumer of readback declares `deterministic: false`

## Rendering

- `RenderingPlugin` (`core/rendering`) owns cameras, shared views, canvas binding, projection, view and frame uniforms, capture, light components and the frame-ordering anchors; it knows no meshes or materials
- Rendering captures derived placement after each fixed tick's placement boundary and every ordinary fixed system. History copies and interpolation record through `world.frameEncoder()`, after pre-frame table growth submissions
- Scene effects run before `OverlaySystem`, overlays between it and `PresentationSystem`, and presentation after that anchor
- `CorePipelinePlugin` owns each view's clear, depth and multisampled color targets, resolve, the opt-in `DepthPrepass` lane, `RenderPhases` and the tonemapping pass
- Depth consumers share core's prepass lane, and renderers supply their depth there; [DepthPrepassRequests](src/core/rendering/targets.ts) owns the request contract
- At most one enabled directional light casts shadows: greatest illuminance wins, then lower eid. Light units and direction live beside the [lighting components](src/core/rendering/lighting.ts)
- Presenting view state grows without recompiling pipelines or layouts, up to [MAX_VIEWS](src/core/rendering/view.ts)
- Presentation owns tonemapping, grading, dithering and display encoding; [Tonemapping](src/core/rendering/tonemapping-state.ts) owns the per-camera contract
- `core/mesh` owns mesh data, GPU storage, built-in primitives and `MeshInstance`, independent of rendering
- `standard/rendering` is the one clustered forward mesh pipeline over both core modules: surfaces, materials, light packing, culling, indirect draws, backgrounds and shadow passes. It records into core's phases
- Variation across instances is per-instance data, never a material per state
- Standard contains no effects; they belong in extras
- Custom materials and backgrounds extend standard through `materialType` with `MaterialPlugin`, and `registerBackground`, never a second standard pipeline
- Registered images warm into world-owned native-size textures with full mips; material layouts bind each image with its hardware sampler, and CPU consumers use `imageView` after warm

### Checking a rendering change

- While iterating, run the tests of the modules the change touches and, if it changes what a view draws, one browser subject that shows it
- The final candidate runs once every `*.test.ts` and `*.node.ts` under `src/core/rendering`, `src/standard/rendering` and `src/extras`, passed explicitly to `bun test`, with `scripts/compile.node.ts`, which holds the exact pipeline counts and labels, and the render allocation oracle:

```sh
bun test $(find ./src/core/rendering ./src/standard/rendering ./src/extras \( -name '*.test.ts' -o -name '*.node.ts' \) -print | sort) ./scripts/compile.node.ts ./diagnostics/readback-allocation/render.oracle.ts
```

- A final candidate that changes what an existing view draws also runs that set and every browser subject that reads pixels through `scripts/lavapipe.sh`; one that only adds a pass no existing subject enables runs its own tests there. The script tests software adapters, not hardware qualification, and runs a `git archive` of the given revision, so commit the candidate first

```sh
sh scripts/lavapipe.sh HEAD sh -c 'bun test $(find ./src/core/rendering ./src/standard/rendering ./src/extras \( -name "*.test.ts" -o -name "*.node.ts" \) -print | sort)'
sh scripts/lavapipe.sh HEAD bunx playwright test -c examples/embedded-scene --workers=1
# Or run every browser subject:
sh scripts/lavapipe.sh HEAD sh scripts/browser.sh
```

- Under Rosetta the container's llvmpipe matches hosted Ubuntu's values except in fog's local-light in-scatter, where `src/extras/fog/temporal.gpu.test.ts` reads none. It, `in-scatter.gpu.test.ts`'s wall test and `lighting.gpu.test.ts`'s three range tests fail there on an unchanged tree; hosted Ubuntu passes `temporal.gpu.test.ts`. `fog.gpu.test.ts` and `filter.gpu.test.ts`, which CI runs on no software adapter, outlast the GPU ceiling there
- A built-in composition change adds an exact native-pipeline count; compile durations are reported by `scripts/compile.oracle.ts` and `scripts/gpu-compile.oracle.ts`, never asserted
- Performance: the [shared transparent-phase oracle](src/core/rendering/shared-transparent.oracle.ts) measures CPU work, the [render allocation oracle](diagnostics/readback-allocation/render.oracle.ts) heap, and the [first-person allocation oracle](diagnostics/first-person-allocation/allocation.oracle.ts) the browser loop of the first-person example without its profiler. Their assertions own the measured scopes and admitted allocations
- glTF pose speed: `bun diagnostics/gltf-pose/ab.ts` with `gltf.wasm.ts` variants while iterating; the [skinning frame oracle](diagnostics/skinning/frame.performance.oracle.ts) checks the final candidate's `cpu-path-fits`

## Physics

Box3D is the correctness authority: world hashes equal its native reference with no tolerance, and authoring takes its definitions whole, with their defaults. Kernel world hashes see only simulation state; allocation, published ECS values and events need their own tests.

- `PhysicsPlugin` (`core/physics`) registers `Body`, `Shape`, the joint kinds and the geometry registries with their defaults; it knows no solver and installs no simulation
- `StandardPhysicsPlugin` (`standard/physics`) owns the whole Box3D-based simulation, including `PhysicsWorldDefinition`. A body belongs to one simulation: a replacement backend consumes core's data and replaces all of standard physics, not single phases
- Standard physics steps at `Time.FIXED_DT` unless `PhysicsWorldDefinition.enableAutomaticStep` is false; fixed systems may call `stepPhysics` with their own timestep and substep count
- The ECS `World` is the only public physics world; the kernel world is an internal resource of it
- A definition field with a Box3D setter applies through that setter at the next fixed sync; a field without one applies at spawn, and its JSDoc says so. Physics compares marked authoring fields against kernel state, never a second copy of ECS values
- Velocity writes and immediate teleports or targets stay calls over the `World`; [the physics API](src/standard/physics/runtime.ts) owns their timing and interpolation contracts
- Live pose and linear velocity are read from `GlobalTransform`; a read function exists only for state not yet published
- Standard physics publishes `Sleeping` on bodies and their attached shapes at fixed synchronization; an attached shape inherits its bound body's marker until detachment, rebinding or body destruction
- Event records and world callbacks name entities by `EntityRef`, which outlives a recycled eid; a query reports the eids of shapes and bodies live when it runs
- The kernel's free functions are the internal Box3D-shaped API; the parity oracles call them as their native C files call Box3D, call for call
- Each phase has one implementation, in the kernel, built into the shared and single-thread artifacts from one source, since a page without cross-origin isolation has no shared memory. The worker count schedules it and is not a code path. TypeScript only coordinates: the public API, the ECS and `GlobalTransform` bridge, pool dispatch, and user callbacks at serial points
- Hosts Shallot owns serve cross-origin isolation: `shallot()`'s `dev` and `preview`, and the native shell. Elsewhere the kernel steps the single-thread artifact after one log naming the missing headers, and no game branches on which
- Core physics recovers its geometry registries, read by fixed body synchronization; standard physics recovers its solver image and ECS bindings. A physics hash does not prove ECS or gameplay recovery
- Built-in fixed simulation is deterministic across runtimes within one engine version. A game's own fixed code preserves this guarantee only with portable math and tick-addressed inputs, but is not required to. Hashes detect divergence across versions
- Standard physics publishes the mover queries and `CharacterPlugin`; movement feel belongs to the game, as in `examples/first-person/src/player.ts`, over published names only

### Checking a physics change

While iterating, run the set of every row the change touches. The common set is `bun check`, `bun run lint` and every `*.test.ts` under `src/core/physics` and `src/standard/physics`. The kernel set adds:

```sh
bun crates/physics/scripts/build-kernel.ts
cargo clippy -p shallot-physics --all-targets -- -D warnings
cargo clippy -p shallot-physics --lib --target wasm32-unknown-unknown -- -D warnings
cargo test -p shallot-physics
bun test ./src/standard/physics/solver/step.gold.node.ts ./diagnostics/box3d-parity/phases.oracle.ts
```

| Change | Loop set |
|---|---|
| Kernel speedup, unchanged behavior | Kernel; `diagnostics/box3d-parity/ab.ts` on the claim |
| Kernel behavior or native boundary | Kernel; the affected `diagnostics/box3d-parity` oracles |
| TypeScript API, ECS bridge, world or pool ownership | Common; the non-allocation `*.node.ts` under `src/standard/physics`; `src/engine/app/plugins.node.ts`; `src/core/transform/{recovery,composition}.gpu.test.ts`; `src/core/rendering/{global-transform,physics-interpolation}.node.ts` |
| Allocation or lifecycle | Common; the affected `*allocation.node.ts` under `src/standard/physics` |
| Character or Player | Common; `src/standard/physics/character-allocation.node.ts`; `examples/first-person/src/*.node.ts` |
| Checks or documentation only | The changed checks; `bun check`; `bun run lint` |

- A speed claim names its scene, thread count and phase before the A/B; only that phase's verdict decides it, and no difference is not equivalence
- The final candidate of a code change runs once every row's set but the A/B, with every `diagnostics/box3d-parity` oracle that can fail on it: one whose sources, imports, corpus, kernel or pin it changes
- A change to `unsafe` Rust also runs its crate's tests under AddressSanitizer, on Mac or Linux with a nightly toolchain: `RUSTFLAGS=-Zsanitizer=address cargo +nightly test -p shallot-physics --lib --tests --target <host triple>`, about 10 s. It reds an overrun or a use after free whose test still passes. Miri also sees memory freed with the wrong size, but takes minutes for the unit tests alone, so run it on named tests
- A test requests the fewest solver threads it needs: the solver spins at its stage barriers, so oversubscribing the host makes it slower
- Under Linux amd64 Rosetta, the checked kernel diverges at varying Geometric Mover steps on an unchanged tree; hosted `checked-kernel` is the authority for that check

## Audio

- `AudioPlugin` (`core/audio`) owns `Sound`, `Listener`, the world's clip registry and `play`. The Web Audio insertion point, `AudioOutput`, is public through `/dom`
- `StandardAudioPlugin` (`standard/audio`) owns the context lifecycle, one AudioWorklet running the audio kernel, the voice pool and clip decoding. Its promise is clip playback, basic controls and spatialization; synthesis, effects, sequencing and acoustics live outside the engine, in `shallot-audio-lab`, and reach the mix through `AudioOutput`'s bus ahead of the one master limiter
- Voice slots are pooled in the audio kernel; control crosses to the worklet as a transferred typed buffer, not over `SharedArrayBuffer`, so audio does not require cross-origin isolation
- Audio is presentation: voice handles live in the runtime, keyed by entity, never in ECS, and every frame reconciles them against `Sound`. [Sound](src/core/audio/index.ts) owns restore behavior

## Multiplayer

Games own intent validation, disclosure rules, gameplay and their server process. The [multiplayer](examples/multiplayer) and [rooms](examples/rooms) examples compose a server and client in one tab by default, or connect to their Bun servers through `?server=`.

A change to the extra runs its cheap and Node tests, both examples' plugin tests and Chromium subjects, then `bun check` and `bun run lint`. A change that also touches rendering or physics follows that section's checks too.

```sh
bun test $(find ./src/extras/multiplayer \( -name '*.test.ts' -o -name '*.node.ts' \) -print | sort) ./examples/{multiplayer,rooms}/src/*.node.ts
bunx playwright test -c examples/multiplayer
bunx playwright test -c examples/rooms
bun check
bun run lint
```

## Code

Three principles shape names and data, in order; an earlier one wins when two conflict:

1. **Self-explanatory where read.** At its call site, with its receiver, arguments and type, a name and the shape of what it takes and returns say what it acts on and what it does; a stranger who has not read the declaration guesses right
2. **Grounded in precedent.** Names, shapes and techniques come from the domain's precedent: Bevy for the ECS and rendering where they carry meaning in Shallot, Box3D and Avian for physics, WebGPU and TypeGPU for the GPU, glTF for assets. A divergence names its reason; a rendering divergence from Bevy names its referent, or the Bevy structure Shallot lacks, in the comment or commit that makes it. Structure, meaning identity, ownership and data layout, is data-oriented: an entity is a row, and behavior is systems over tables. A structure Bevy lacks comes from data-oriented precedent. An object-oriented engine's structure, such as a container object that owns its parts' data, needs the reason its problem holds in Shallot, and without data-oriented precedent it goes to the maintainer
3. **Concise.** A name does not repeat what its receiver, module or type carries, and a shape carries nothing its user does not need

A choice the principles leave open is taste, and goes to the maintainer.

- A name means one thing across the tree, one act takes one verb and one shape, and a noun beats a participle ([TigerStyle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md), Naming Things)
- One fact has one name, one representation, one producer and one path, and one algorithm has one implementation; a second spelling, a second copy or a forwarding wrapper goes
- JSDoc states the contract the signature cannot: units, ownership, lifetime, frame timing and what is refused. It carries no `@example`; examples live in `examples/`
- A comment states its fact plainly, all of it and no more. It does not restate the code, walk through it, or tell how it came to be: no history, how it was found, or alternatives rejected ([Google TypeScript Style](https://google.github.io/styleguide/tsguide.html#comments-documentation), Comments and documentation)
- A comment names a precedent only where its reader acts on it: the source the code is read against, or a divergence and its reason. Following the referent goes unsaid; a precedent is not a reason, so the reason itself is written

### Heavy work

- Heavy computation runs in WASM or on the GPU; TypeScript coordinates it and runs lightweight gameplay
- TypeScript that needs runtime-specific tricks to meet a performance target moves to WASM or the GPU
- WASM code takes the shape of the implementation it ports first. A departure for speed names why that shape is slower here and grounds the technique in a WebAssembly precedent named in the comment or commit that makes it

### Code-authored worlds

- A one-off entity is written straight out: create, then adds
- Repeated content uses a typed table and a function that creates one entity and returns its eid
- Needed eids are kept as variables or return values, never names. See `route` in [first-person's Demo](examples/first-person/src/demo.ts)

## Tests

An oracle is a manual measurement, `*.oracle.ts`, run by path; a browser subject is a directory with its own Playwright config.

### Tiers

| Tier | Files | Timeout |
|---|---|---|
| Cheap | `*.test.ts` | `TIMEOUT.cheap` |
| GPU | `*.gpu.test.ts` | `TIMEOUT.gpu` |
| Node | `*.node.ts` | `TIMEOUT.node` |
| Browser | `*.e2e.ts` | `TIMEOUT.browser` per subject |
| Build/startup | | `TIMEOUT.startup` |
| Manual oracle | `*.oracle.ts`; run by path | unbounded |

- Shared timeouts and browser configuration live in [the `./testing` subpath](src/project/testing.js). Ceilings catch hangs and runaway work, not performance regressions; hosted [slow-test warnings](scripts/report-slow-tests.ts) fire above half the CI ceiling and name the remedy
- A GPU wait has no wall clock of its own: validation errors and device loss fail it, and the tier ceiling catches a hang
- A test whose prerequisite is missing fails, never skips

### Writing tests

- Module promises are tested beside their owners and through public examples; a test's name states what it proves
- Quarantine uses `test.todo`, runnable with `--todo`; a known failure stays failing until fixed
- Gameplay assertions drive the composed world through [World.tick and World.step](src/engine/ecs/world.ts). Fixed systems read tick time; simulation and draw read the virtual frame clock. Pause and scale pace `step`, never explicit ticks
- Simulation lives in components and declared recovery participants; derived presentation reconciles after restore. [Plugin.recovery](src/engine/app/index.ts) and [World.snapshot/restore](src/engine/ecs/world.ts) own capture and ordering contracts
- GPU files run serially on one device with small compositions; each file acquires and warms its independent worlds once in `beforeAll`, and tests time only their work
- Browser subjects keep Playwright and Vite configs together and spread `BROWSER_CONFIG` from `@dylanebert/shallot/testing`; a configured `webServer` spreads `WEB_SERVER_CONFIG`. `BROWSER_CONFIG` holds the test and expect timeouts, which on CI are `BROWSER_CEILING`. The engine-wide [browser command](scripts/browser.sh) owns the subject timeout and worker cap; copied projects use Playwright's defaults for those two
- Each browser-server port belongs to one Playwright config across `examples`, `scripts` and `src`
- A rejection Playwright settles is awaited as its message, never through `expect().rejects`, which stalls it for seconds ([oven-sh/bun#33261](https://github.com/oven-sh/bun/issues/33261))
- Bun child processes spread [the executable and host identity](scripts/bun-child.ts) into object-form spawn options
- After a test child exits, remove directories it used with [removeTestDirectory](scripts/test-directory.ts); Windows can release its file locks after the exit is observed

### Choosing evidence

- Frame evidence uses the cheapest observable: CPU state, then GPU readback, then browser pixels, then a person
- Full default-renderer or physics-kernel compositions, especially multi-world isolation claims, belong in Node
- Device-backed checks record adapter classification, and a hardware claim requires a real adapter
- A browser check runs headless and holds only what needs the built page: assets, cross-origin isolation, focused input and presentation into the canvas. It accepts software adapters and requests no adapter itself
- A browser check on a running page that does not read its frames holds them with `holdFrames` from `./testing`
- `captureFrame` reads a running canvas's rendered target at its own backing size in the presenting frame; `captureTexture` reads a camera's rendered texture target at its own size after stepping. Other owned textures use `probeTexture`
- A page screenshot proves the composited page at CSS size × device scale; use a stepped app and semantic screenshot regions. What a physical display presents belongs to the display run
- Goldens cover only defects cheaper evidence cannot show, and are never updated to make a check pass

### Performance and memory

- Steady engine work allocates nothing beyond the host API allocations its allocation oracle admits
- An allocation gate measures what a shipped game allocates: runtime flags may make code optimize sooner, never differently, and a run lasts until its steady code has finished optimizing
- A memory claim creates and disposes its subject, returns to baseline and fails on a deliberately leaking control; retention is measured after GC, and sampler sites are diagnostics, not results
- Performance uses counted work and same-machine ratio oracles; real-hardware timings name the hardware and are reported, never asserted

| Claim | Tool / tier |
|---|---|
| Deterministic work and owned counts | Stepped world assertions and engine counters / cheap |
| JavaScript retention | `FinalizationRegistry` under `Bun.gc(true)` / Node |
| WASM memory | Feature-gated counting allocator and `memory.buffer.byteLength` / Cargo |
| Steady JavaScript allocation | V8 sampling heap profiler over a GPU-backed Node child with Dawn's `webgpu` / Node |
| GPU release | Counting wrapper over a real Dawn device / GPU |

### Manual measurements

- An oracle runs when its claim or tool changes, its result is recorded in its commit message, and it is repeated only for a named doubt; the tree keeps the tool, never a run's output
- A display run is the manual oracle for presentation on the physical monitor `SHALLOT_DISPLAY_SEAT` declares: refresh-paced play, and a real adapter in a browser where headless reaches none. It runs only when the maintainer starts it, and takes that monitor's keyboard and cursor while it runs
- A virtual compositor is not desktop isolation: X11 pathname sockets and the session bus can remain shared despite a private `XDG_RUNTIME_DIR`. A one-off native-host boundary run uses a disposable VM or verified private mount, PID and network namespaces, with private `/tmp`, `/run` and HOME/XDG directories and no shared session bus; Wayland-only fixtures disable Xwayland. Verify that boundary before starting a display server or client, so virtual testing never replaces a live desktop's socket

## CI and hosts

[CI](.github/workflows/test.yml) owns host and tier commands and judges compatibility on those hosts; a local run does not.

- A check runs on the cheapest host that can fail on it. [test-hosts.ts](scripts/test-hosts.ts) names the files and browser subjects CI runs on fewer than every host and why; each host-only class keeps cheap files that fail it on its host
- A failing push run on main does not block landing; a release waits until every failure on main is answered
- A dependency or infrastructure failure is named as such, not quarantined as a test
- For a failure only one hosted OS shows, run that OS and tier before landing: `gh workflow run test.yml --ref <branch> -f os=<os> -f tier=<tier>`
- Windows GPU and Node tiers use software WARP; [dawn-host.ts](src/engine/runtime/dawn-host.ts) owns Dawn's Windows host-name requirement
- `scripts/native-smoke.ts` checks a packed consumer's native launch. Hosted Linux and Windows jobs are the gates; Mac and hardware smoke runs are one-off qualification runs, recorded in their commit and outside every local and pre-land check. On Apple Silicon macOS such a run requires hardware in the system and portable backends, including a copied release launched through `open` with the source project unavailable
- `linux-native` runs the Linux paths, checking process-group behavior and WebGPU canvas images on composited X11 with software graphics. Canvas readback is not physical-monitor presentation or hardware qualification
- Release-time qualification stays outside the push sweep: hardware oracles, display runs, the packed release candidate, created projects on newest-in-range dependencies, the published-pin run, Mac and Windows native launch, software WebGPU capability, and every example drawing in real Safari
- No push runs on a Mac, since hosted Macs were too often unavailable. A change to a file `test-hosts.ts` keeps to `darwin` runs that file on a Mac before landing. Before a release, `sh scripts/mac.sh` runs every tier on the candidate on Apple Silicon, headless; the qualifying commit records it
- Before a release, `bun test ./scripts/created-projects.oracle.ts` creates each template under another name from the packed package, installs the newest dependencies its ranges allow, and runs the workflow `create` wrote for it. It needs the network and Chromium, and takes about 10 minutes on an M4 Max; `-t 'from hud '` runs one template. On every push, the packed tests typecheck each copy offline and load its browser tests in Node, which cannot import the installed engine's TypeScript
- Before a release, on an unlocked Mac with Safari's remote automation enabled, run `bun scripts/profile-safari.oracle.ts <candidate-checkout> <new-output-directory>`. The checkout needs its dependencies installed. The oracle builds every example, opens it through `/usr/bin/safaridriver`, refuses hidden documents, waits for loading handoff and first update, and asserts nonblank scene-only screenshot pixels. It also opens the profiler where installed, dispatching both F3 `key` and `code`. Screenshots and JSON state go to the output directory; record the run and paths in the qualifying commit. This is real Safari qualification, not Playwright WebKit or a push check
- The same oracle's `--reject-timestamps` option injects a wrapper before page modules load: timestamp query sets become occlusion sets so timestamp writes fail native validation ("query type is not timestamp"), and resolving those sets exceeds their query count to fail `resolveQuerySet` validation. Use it to check timestamp-rejection fallback against a checkout; it does not reproduce the unknown Safari state that originally rejected timestamps

## Examples

Examples are the outer loop: a user's problem exposes a missing mechanism, and the owning module fixes and proves it, never the example.

Lead with the problem, not the feature. Use the simplest design you would recommend for a real game with that workload. If scale justifies a different design, demonstrate that scale. Measure performance claims on the target they describe.

### What an example is

- Each example lives in its promise's repository, under `examples/<name>`, in the shape of a copied user project, and its `index.html` carries one `<meta name="description">` describing it
- Each example's `<title>` is its directory name
- `minimal` starts the game in `src/main.ts`; `index.html` loads that module without configuring `runApp`
- Each example paints `[data-shallot-bootstrap]` before its module loads and uses `minimal`'s `public/startup.js` for errors before handoff. The default web loading screen finds and removes it on takeover; pass `loading` only to customize that behavior. An example with its own loading is named with its reason in `scripts/check-example-ui.node.ts`
- An HTML HUD is a game plugin. Its system `setup` mounts the overlay after build warm-up and before the first draw; the world owns disposal. Compose the same plugin in the game and its browser fixtures. UI that steps or restores the world mounts from the entry after `await runApp`, as in `physics`
- One problem per example; only `first-person` and `physics` compose many
- An example takes the view its problem needs; a scene seen from outside orbits with `OrbitPlugin`
- Every public promise is owed an example whose answer depends on it
- There are no duplicate demonstrations; the one showing the engine at its best stays
- Each example has a check that fails when its answer breaks, or the example is removed
- A change to an example also runs the engine tests that read it, `rg -l 'examples/<name>' src scripts diagnostics`, apart from manual oracles, and the Node tests that copy a template through `shallot create`, `rg -l '"create"|runCreate\(' src scripts -g '*.node.ts'`

### How it looks

- An example's UI shows only what its player needs; a control that explains itself carries no label
- What is tied to a place in the world is drawn there, in world space; the overlay holds the rest
- A lone-subject example follows `minimal` and is added to `scripts/check-cube-scenes.node.ts`
- The subject accent is the brightest, most saturated thing in frame, lit and shaded faces separate, and a cast shadow reads as shade, not as the clear color
- Examples use `PALETTES["aperture-carbon"]` from `diagnostics/default-look/palette.ts`, with shadow-casting warm suns and cool ambient lighting
- A panel's fixed label column fits every label it holds, a toggle's dependents stay visible beneath it and are disabled when inactive, a toggle moves neither the panel's bounds nor its top-left, and changing text moves no control
- Copy UI values from `EXAMPLE_CONTROLS` in `diagnostics/default-look/palette.ts`; copied user projects never import from `diagnostics/`

## Dependencies and releases

### Migration and changelog

- If upgrading requires an app change, describe it in the commit message. At release, include the steps in the release notes, starting from the last published version
- `CHANGELOG.md` holds one entry per published release, written at release by its author from the commits since the last tag, for users of that release. An entry is a human pass, concise and formulaic so judging it is quick: lowercase lines of what was added, fixed, changed or removed, with no editorializing or narration. Unreleased work gets no per-commit entries

### Plugin packages

- A plugin package declares `@dylanebert/shallot` as a peer; the range is its compatibility
- It carries the npm keyword `shallot-plugin`, and its README shows the install and the code a game adds to use it

### Changing and publishing

- A pin is the last verified version; until the release-candidate bump, it moves only for a named defect
- Source and examples self-reference the package name without a dependency entry
- A runtime dependency is added only for what Shallot cannot reasonably carry itself; a table or helper of a few dozen lines is carried in the module that uses it, naming its source
- `@types/node` and `@webgpu/types` stay runtime dependencies because public types point at source
- A link cannot prove what ships: CLI, manifest, dependency, runtime or native-shell changes require a packed tarball installed in a scratch project
- Package-test fixtures use [the frozen, offline installer](scripts/packed-install-spawn.ts) in independent scratch roots
- A breaking change updates every affected dependent in the same landing
- Removals and reshapes strip unusable code; rebuilding and additive or hardening work follow the settled engine, not each intermediate state
- Bun's name and version identity can silently defeat staging or restoring a tarball with a published version
- `main` carries the next unpublished version; the commit after publishing advances it, and a commit is not a release
- Push one `v<version>` tag from the commit with that `package.json` version. [release.yml](.github/workflows/release.yml) creates the GitHub Release with the four Linux and Windows shell archives; it does not publish npm. Manual dispatch builds all six archives as run artifacts without publishing
- On Apple Silicon, check out the tag in a clean tree. Run `bash scripts/release-mac-shells.sh build v<version> /absolute/output` to build and inspect both Mac archives without publishing. After the tag run succeeds, run `bash scripts/release-mac-shells.sh upload v<version> /absolute/output` with authenticated `gh` to attach the Mac archives and regenerate `SHA256SUMS` for all six. Do not overlap the upload with a rerun of the tag workflow. Retries keep existing archives and checksum their published bytes
- Stable: `bun publish`, npm `latest`, GitHub Latest. Prerelease: `bun publish --tag next`, GitHub Pre-release
- A release line keeps one prerelease identifier; identifiers sort alphabetically
- A module, example or tool retires by tagging its last commit `archive/<name>`, then deleting it in a commit naming the failure; there is no archive directory
