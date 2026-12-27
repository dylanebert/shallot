# Migrating to 0.11

Start with the compiler errors in your app. Search this guide for the old symbol or behavior. If you are already on 0.10.5 or 0.11.0-next.0, see the [orbit turn](#orbit-turns-by-a-share-of-the-viewport) and [manually built input and time values](#manually-built-input-and-time-values) for 0.11.0-next.1. If you are on 0.11.0-next.1, see [Fly publish requires a persistent volume](#fly-publish-requires-a-persistent-volume), [Multiplayer](#multiplayer) and the `entities` field of a hand-built `View` under [camera preparation](#camera-preparation-precedes-frame-setup) for 0.11.0-next.2. If you are on 0.11.0-next.2, see the `baseColor` field of a hand-built `View` under [camera preparation](#camera-preparation-precedes-frame-setup) and the `PhaseRenderer.prepass` target layouts under [renderer bindings and prepass targets](#renderer-bindings-and-prepass-targets) for 0.11.0-next.3. If you are on 0.11.0-next.4 or earlier, see [Effect stack replaces vignette](#effect-stack-replaces-vignette) and [Fly publish keeps the Machine's size](#fly-publish-keeps-the-machines-size) for 0.11.0-next.5. The other entries cover changes already shipped in 0.10.x. For the engine's layers and extension rules, see [CONTRIBUTING.md](CONTRIBUTING.md).

Code fragments assume an owning `world`, an existing entity `eid`, and the imports named in the surrounding text.

## Packages and build

### glTF loading moves into the engine

Remove the deprecated `@dylanebert/shallot-gltf` dependency (`bun remove @dylanebert/shallot-gltf`) and change its imports to `@dylanebert/shallot/gltf`. Rename `parse` to `parseGltf`. `spawnGltfScene(world, gltf, placement)` now returns a `GltfSceneInstance` instead of an entity-id array; use its `.entities` for the spawned ids. Add `GltfPlugin` to the app's plugins when loading scenes with skins or morph targets; static scenes do not require it. CPU-only `parseGltf` and `loadGltf` do not require the plugin.

### Web builds name their files relative to the page

`shallot()` now builds with Vite's `base: "./"` unless your config sets `base`, so the output loads under any path, as itch.io and a subpath host serve it. A game that serves its page at nested routes through the History API sets `base: "/"` in its Vite config to keep root-absolute URLs.

### Fly publish requires a persistent volume

Publish no longer updates a linked Fly app without one 1 GB `shallot_data` volume attached at `/data` in `iad`. Back up any records on the old Machine. To publish to a fresh app, set `shallot.publish.server.app` in `package.json` to an unused name and publish again. Write records under `process.env.SHALLOT_DATA_DIR` and restore any old records separately. Publish does not change or delete the old app.

### Fly publish keeps the Machine's size

A new Fly app now gets a `shared-cpu-4x` Machine with 1 GB, about $8.78 a month if never idle, instead of `shared-cpu-1x` with 256 MB. An app you already published keeps its size and price, and publish names the limit when that size is smaller than the default. Four active players in the multiplayer example need the new default. To resize, run `"<flyctl>" scale vm shared-cpu-4x --app <app>` with the Fly CLI path publish prints; publish no longer refuses a resized Machine.

## Multiplayer

`ServerSession.server.disconnect` takes a `ClientId`, not a connection entity id. Retain the `clientId` argument supplied to `Game.onJoin` rather than the entity id. To disconnect the seat in a synchronous server intent callback, read `server.peers.get(eid)?.clientId` while that entity still belongs to the requester.

A 0.11.1 page and a 0.11.0 server cannot connect to each other, nor the reverse. Publish both together, and expect a page opened before the update to need a reload.

## Rendering

### A second camera and the first canvas

In 0.10 a camera without a target auto-bound the document's first canvas only while no other camera held it; a second such camera stayed unbound and drew nothing. Now every camera without a target joins the first canvas, and cameras sharing a canvas or texture draw bottom to top by the new `Camera.order`, the bottom one clearing. `attachCanvas` on a canvas another camera of the World holds joins it the same way, where 0.10 let both cameras present over each other. A camera that drew nothing in 0.10 now draws on top of the first: give it its own target, or remove its `Camera`.

```ts
// 0.10: a second camera without a target drew nothing
world.add(eid, Camera);
```

```ts
// 0.10.1: give it its own target
world.add(eid, Camera);
attachTexture(world, eid, { width: 320, height: 180 });
// or stack it over the first camera on purpose
world.add(eid, Camera, { order: 1 });
```

### Camera preparation precedes frame setup

Camera producers that previously ran before `BeginFrameSystem` must run before the new `PrepareViewsSystem`, which binds, orders and sizes target cameras before shadow fitting. View consumers run after `PrepareViewsSystem`. A hand-built `View` now supplies `aspect` (projection width/height), `normal` (`null` without a normal target), `baseColor` (`null` without a base color target) and `entities` (`null` without an entity target); `viewport` is optional. Existing cameras without `CameraViewport` keep full-target presentation.

### View uniforms use Bevy's matrix names

`ViewUniforms.viewProj` is now `clipFromWorld` and `invViewProj` is `worldFromClip`, as in Bevy's `View`; `computeViewProj` is now `computeClipFromWorld`, which also takes an optional view→clip output. Rename each read in a material, background or extension shader. `ViewUniforms` gains `viewFromWorld` and `clipFromView` after its existing fields, so a shader reads the view and projection matrices instead of uploading its own; existing byte offsets are unchanged, and a raw WGSL struct that declares only the leading matrix still binds.

`RenderContext.viewStaging` now spaces slots by `VIEW_BYTES`, not 256 bytes. Use `VIEW_BYTES` from `/rendering` when indexing slots and TypeGPU's `memoryLayoutOf(ViewUniforms, ...)` for field offsets. The internal `VIEW_STRIDE` constant is removed.

### Renderer bindings and prepass targets

`engineLayout` gains `prepassDepth`, `prepassNormal` and `ambientOcclusion` texture bindings. Code constructing its own group 0 must supply them; prefer the renderer's prepared groups.

The `pointLights` and `ambientOcclusion` bindings in `engineLayout` are now fragment-only, rather than visible to both vertex and fragment stages. Its `meshQuant` binding and `materialLayout`'s built-in `eids` and `globalTransforms` bindings are now vertex-only, rather than visible to both stages. Custom shaders reading these bindings in a removed stage fail validation. Move reads and calculations to the permitted stage and pass needed values through a varying, or supply a separate binding visible to the stage that needs it.

Material and background layouts now validate complete per-stage WebGPU binding budgets, including engine and shadow bindings; transparent pipelines also count registered fog. Reduce owned bindings or their stage visibility if preparation refuses the layout. Custom material varyings are checked against the device's inter-stage-variable limit; reduce varyings if refused.

A `PhaseRenderer.prepass` receives, in this order, a `NORMAL_FORMAT` color target when `view.normal` is set, a `BASE_COLOR_FORMAT` (`rgba8unorm-srgb`) target when `view.baseColor` is set and an `ENTITY_FORMAT` (`r32uint`) target when `view.entities` is set, each present one at the next location from 0. Layouts without a base color target are unchanged; a base color target follows normals, and entities follow it. Declare exactly those targets. Write world normals encoded as `normal * 0.5 + 0.5`; to the base color target the draw's linear base color before lighting, with alpha 1; and to the entity target a `u32`: the eid the draw shows, or `0xFFFFFFFF` for a draw with no entity, since a depth-winning draw that leaves a target unwritten keeps what it occludes there. Otherwise do not enable those prepasses for a renderer that cannot supply them. Standard fills the base color target by running a material's fragment in the prepass, where `ctx.prepass` is true, `ctx.alphaMode` is 0 and lighting returns zero: it records the base color argument of the last `lit` or `applyPbrLighting` call that runs, ignores color computed from lighting's result, and records the returned rgb where no call runs. A custom material read through `BaseColorPrepass` computes its lighting inputs without depending on `ctx.prepass`, `ctx.alphaMode` or a lighting result. Material types reading `prepassDepth` or `prepassNormal` must declare `readsPrepass.depth` or `readsPrepass.normal` respectively.

### GPU light and entity-instance rows

`PointLightGpu` from `/standard/rendering` gains `layers: u32`, a 32-bit render-layer mask. A manually authored light record writes `1` for layer 0, or the intended mask; zero matches no camera. Its stride is now 64 bytes rather than 48. Derive strides and offsets with TypeGPU's `sizeOf` and `memoryLayoutOf` instead of retaining the old byte constants.

The entity table returned by `meshInstanceTable(world)` gains `layers` in existing padding, with bit 1 of `flags` indicating that `RenderLayers` is present; without that bit, the effective mask is `1`. Preserve those fields when publishing alpha or bounds directly. `MeshInstanceInput` remains the producer/material schema, with unchanged stride and field offsets; producer-table rows belong to layer 0. If an explicit material binding used `meshInstanceTable(world).typed` against `MeshInstanceInput`, use `meshInstanceTable(world).buffer` instead: the raw buffer binds the unchanged material-field layout without claiming that the entity and producer schemas are identical. Standard supplies this binding automatically.

### Render passes execute bundles directly

`executeRenderBundles(pass, bundles)` is removed. Call `pass.executeBundles(bundles)` directly.

### Effect stack replaces vignette

`@dylanebert/shallot/vignette` and `VignettePlugin` are removed. Import from `@dylanebert/shallot/effect-stack` and use `EffectStackPlugin`, also exported from the root and extras entries. `Vignette` keeps its fields and defaults. The plugin now also supports camera components `LensDistortion` and `ChromaticAberration`, fused with vignette into one pass before tonemapping.

### AgX uses a default-contrast LUT

`TonemappingMethod.AgX` now uses a log transform and default-contrast LUT instead of the analytic approximation. Its displayed colors change without an API change. Review AgX scenes and capture expectations; retune exposure or color grading if your look depended on the old approximation.

### Orbit follows interpolated targets

`Orbit.target` now follows interpolated fixed placement at display refresh, snapping the whole follow pose on between-tick teleports. Remove game-side target interpolation that would apply it twice; review camera captures taken between ticks.

### Orbit turns by a share of the viewport

`Orbit.sensitivity`, radians per pixel, is now `Orbit.rotateSpeed`, radians per drag across the focused viewport's height; the default is 3.8. Multiply an old value by the viewport's CSS height it was tuned at: `0.005` on an 800 px viewport becomes `rotateSpeed: 4`. Without a focused CSS viewport, orbit uses the camera's texture destination height; without either height, dragging does not turn the orbit. `smoothness` defaults to 0.5 instead of 0.3; set it to 0.3 to keep the old damping. By default, C recenters to the last authored yaw, pitch, distance, size and pan in `Free` mode when not flying; set `recenter: 0` to leave C to the game.

## Input and time

### Manually built input and time values

A `PointerButtonEvent` in a fixture or adapter now supplies `shiftKey`, `ctrlKey`, `metaKey` and `altKey`. Use the modifier state at the button event, or `false` for modifiers that were not held. Hand-built `Pointer` values now supply `motion` and `wheel`, and hand-built `Touch` values supply `events`; use empty arrays when there are no events to report. Engine-owned input values already populate these fields.

A hand-built `Time` value now supplies `fixedTickRevision`. Start at `0` and increment it when jumping the fixed clock, not on ticks or snapshot restore. Values read from `world.time` already include it.

## Materials

### Standard material texture roles and vertex color

`StandardMaterial` now multiplies base color by the mesh's `color` stream, including alpha; an absent stream remains white. It accepts `normalMapTexture`, `metallicRoughnessTexture`, `occlusionTexture` and `emissiveTexture`, with `normalMapChannel`, `metallicRoughnessChannel`, `occlusionChannel` and `emissiveChannel`. `baseColorChannel` also selects the base-color UV set. Channels are `0` (UV) or `1` (UV_1, falling back to UV when absent).

Register normal, metallic-roughness and occlusion images with `registerImage(world, source, { isSrgb: false })`. Their ids belong to a separate linear registry; do not use a color-image id for a data texture. Base color and emissive keep the default sRGB registration. Metallic-roughness uses G for roughness and B for metallic; occlusion uses R. `normalMapScale` scales normal X/Y, and `occlusionStrength` mixes unoccluded with sampled occlusion. Both default to `1`. A normal map needs the mesh's tangent stream; without it the geometric normal is retained.

Each texture also accepts its own `baseColorTransform`, `normalMapTransform`, `metallicRoughnessTransform`, `occlusionTransform` or `emissiveTransform`: `{ offset, rotation, scale }`, with identity defaults. Coordinates are scaled, rotated counter-clockwise in radians around the origin, then offset, after selecting the channel.

Use `StandardMaterial()` to fill new row fields. Hand-built `StandardMaterialInput` rows write `-1` for absent texture ids, `0` for all channels, and `1` for `normalMapScale` and `occlusionStrength`. Each transform row writes scalar `offsetX`, `offsetY` and `rotation` as `0`, and `scaleX` and `scaleY` as `1` for identity. Recompute row strides and binding numbers from their schemas. This also changes the parameter schema of `Materials`, `VertexMaterialType` and `pbrInputFromStandardMaterial`; use the complete `StandardMaterialInput` schema instead of a copy of the old row. Custom material maps use the image binding kind described below.

Fragment contexts gain `rawWorldNormal`, the unnormalized interpolated world normal (Bevy's `PbrInput.world_normal`). `worldNormal` remains normalized (Bevy's `N`). Use the raw normal with the interpolated tangent for a MikkTSpace normal-map basis, normalizing only the mapped result. Both values come from the existing normal varying. A hand-built context passed to `pbrInputFromStandardMaterial` also supplies `instanceRow` (the instance-data row), `uv1` (falling back to `uv`), `color` (white without vertex color) and `tangent` (zero without a tangent stream); prefer passing the renderer's fragment context.

The glTF importer now maps these textures, their UV sets, normal scale and occlusion strength, and applies vertex color instead of reporting the textures unsupported. It maps `KHR_texture_transform` independently on every texture, including the extension's `texCoord` override. UV sets above 1 remain reported by name.

### Custom materials bind individual images

`ImageBindings`, its shared arrays, `imageSettings` and shared sampler, `sampleImage`, and `imageArray` are removed. Replace `imageArray` with `registerImage(world, source)` during initialization, then use `imageView` or the material image binding kind after warm. `registerImage` still returns independent color and data ids. Images retain their native dimensions and full mip chains.

In `materialLayout`, replace the array and settings bindings with `{ type: "image", field: "textureId" }`, where `textureId` names a `u32` or `i32` field in the material's parameter row. Add `isSrgb: false` for data-image ids. A binding named `map` supplies the 2D texture `layout.$.map` and filtering sampler `layout.$.mapSampler`; sample them with TypeGPU's `std.textureSample` or `std.textureSampleGrad`, without an array layer or settings texture. Each image binding occupies two binding numbers. A `-1` id selects a 1×1 fallback; an unloaded or unknown nonnegative id also selects the fallback and warns once, unless it was registered before warm on a host with no image decoder, such as Node.

CPU code needing a registered image view calls `imageView(world, id)` from `@dylanebert/shallot/rendering` after warm. Pass `{ isSrgb: false }` as the third argument for data-image ids. The returned `GPUTextureView` refers to a world-owned texture that lives until world disposal; do not destroy the texture. Unloaded or unknown ids return the role's 1×1 fallback view.

### Material binding kinds take options

Texture and sampler entries in `materialLayout` and `backgroundLayout` name one kind, `"texture"` or `"sampler"`, and choose the WGSL type through options. Rename each entry; the layouts and shaders they produce are unchanged.

| 0.10 | 0.10.2 |
|---|---|
| `{ type: "texture-2d" }` | `{ type: "texture" }` |
| `{ type: "texture-2d-array" }` | `{ type: "texture", dimension: "2d-array" }` |
| `{ type: "texture-depth-2d" }` | `{ type: "texture", sampleType: "depth" }` |
| `{ type: "sampler" }` | `{ type: "sampler" }` |
| `{ type: "sampler-comparison" }` | `{ type: "sampler", samplerType: "comparison" }` |

### Optional mesh streams and material color

`color` is removed from the material vertex input. Fragment `ctx.color` now reads optional mesh RGBA when the material declares `fragmentInputs: { color: true }`; otherwise it remains white. `Meshes.add` accepts `color` (four floats per vertex), `uv1` (two) and `tangent` (four, unit xyz and w ±1) beside the base `vertices`. Materials request the latter with `fragmentInputs.uv1` and `.tangent`; absent values are `ctx.uv` and `vec4f(0)`. Tangents reach fragments in world space, with handedness corrected for mirrored instances. Material vertex functions opt into reading `input.localTangent` and writing `worldTangent` with `vertexTangent: true` on `materialType` or `extendedMaterial`. `worldTangent.xyz` is a world-space direction; the renderer normalizes it before interpolation and corrects its `w` handedness for mirrored placement. The local tangent is zero if the mesh has none. Without this opt-in, tangent handling is unchanged; `uv1` and `color` remain fragment-only. `Materials` and `extendedMaterial(Materials, ...)` declare all three inputs.

GPU producers writing `MeshQuant` change `uvScale` from `vec4f` to `vec2f` and add `streams: u32`, zero when there are no optional streams. Stride stays 48 bytes; position and UV lane offsets are unchanged. Raw writers put `streams` at byte 40 as a u32, leaving byte 44 as padding. For meshes declaring `Mesh.streams`, this is the vec4u index in `vertices` where the family's optional words begin; the layout is documented on `Mesh.streams`.

### Material rows choose their cull mode

A material row takes `cullMode` beside `alphaMode`, as a `GPUCullMode` (`"back"` by default, `"none"` or `"front"`), in `add`, `setAt` and `update`. `MaterialHandle` and `MeshMaterial` gain its `cullMode` code (`CullModeCode`, back `0`). `StandardMaterial({ doubleSided: true })` shades back faces with the flipped normal; give such a row `cullMode: "none"`, as glTF's `doubleSided` does both. Fragment contexts gain `frontFacing`.

```ts
materials.add(StandardMaterial({ doubleSided: true }), { cullMode: "none" });
```

- `MaterialSource.alphaKeys` is renamed `pipelineKeys`. For each row it holds, a source sets bit `1 << pipelineKey(alphaPipelineKey(alphaMode), cullMode)`, where `alphaMode` is the row's `AlphaModeCode` and `cullMode` its `CullModeCode`; both functions come from `@dylanebert/shallot/standard/rendering`. A source holding only back-culled rows keeps its value. An optional `cullMode(row)` reports a row's code for CPU transparent sorting.
- `MeshInstanceInput` gains `cullMode: u32` in existing padding; stride and the other offsets are unchanged. A producer row writes its handle's `cullMode`, `0` for back; the entity table's `layers` moves to the next word.
- `StandardMaterialInput` gains `doubleSided: u32`; `StandardMaterial()` fills it, and a hand-built row writes `0`.
- A hand-built `Draw` may set `cullMode`; omitted, it culls back faces
- Replace `Draw.materialType` with `material`, the material row whose images the draw binds: `const draw: Draw = { name: "quad", material: handle, mesh, alphaPipelineKey: alphaPipelineKey(handle.alphaMode), args };` where `handle` is returned by `Materials.add`. Producer `MeshInstanceInput.materialType` and `.material` remain unchanged

### Fragment contexts gain prepass

A material's fragment also runs in the depth prepass, the normal prepass and shadow maps, where its lighting is stubbed and `fragCoord` is that pass's target. `ctx.prepass` is true there and false in the color pass; put storage-buffer and storage-texture writes under `if (!ctx.prepass)`.

`lit` now returns zero radiance in every depth pass, and `applyPbrLighting` returns emissive alone. An alpha cutoff derived from lit color therefore sees those values there. Derive coverage from material data rather than scene lighting when it must agree across passes. The normal prepass writes the normal of the fragment's last lighting call, or the interpolated normal if there is none.

## Physics

### Physics world definitions name automatic stepping

`PhysicsWorldDefinition` gains `enableAutomaticStep`, defaulting to `true`. A complete hand-written definition supplies `enableAutomaticStep: true` to preserve automatic simulation; partial resource configuration keeps the default. Set it to `false` only when calling `stepPhysics` yourself from a fixed system ordered after `StepPhysicsSystem`. The optional `maximumMemory` keeps the shared kernel's default 1 GiB ceiling unless explicitly set.

Complete hand-written definitions also supply `restitutionIterations: 2`, `enableRestitutionPropagation: false` and `isotropicInertiaTolerance: 0.2`, matching the new defaults. Partial resource configuration keeps these defaults. The Box3D reference update changes simulation results and hashes; regenerate version-specific replay expectations rather than comparing hashes across engine versions.

### Physics geometry definitions admit generated forms

`PhysicsMesh` and `HeightField` are now unions including generated geometry. Existing literal definitions still work, but code reading their fields must narrow first, for example with `"vertices" in mesh` or `"heights" in field`. Use `Extract<HeightField, { heights: Float32Array }>` for a grid-only height-field annotation and `Extract<PhysicsMesh, { vertices: Float32Array }>` for an explicit mesh definition. An interface cannot extend either union; use a type intersection or a narrowed variant instead.

### Physics hull and tree output records

`HullData` gains `edgeCosines`, one cosine per undirected edge (`edgeCount / 2`). Code constructing or copying these output records must retain the generated values; prefer `createHull` and `makeBoxHull` over hand-built records. Existing readers need no change.

`PhysicsTreeNode` gains `proxyId`, the leaf's proxy ID or `-1` for an internal node. Hand-built node records must supply it. `getPhysicsTreeNode(world, tree, index)` takes a current topology index, not a proxy ID; mutations can relocate nodes. Traverse from `getPhysicsTreeStats(world, tree).root` through `child1` and `child2`, and use a leaf's `proxyId` for proxy operations rather than its node index.

Saved `savePhysicsTree` images from earlier patches are incompatible with `loadPhysicsTree`. Rebuild the tree from source geometry and save a new image with this engine version.

### Contact events identify compound children

`PhysicsContactEvent` gains `childIndex`, identifying the compound child within its shape pair (`0` for a non-compound pair). Hand-written event records and fixtures must supply it; event consumers can keep reading their existing fields.

## ECS and transform

### Adding an attached component replaces its values

In 0.10, `world.add` on an entity that already held the component left its values unchanged and warned. Now it replaces them, as Bevy's `insert` does: supplied fields take their values, omitted fields take the declared defaults, or 0, and every field publishes a change. A call that relied on the old no-op to ensure presence resets the component; guard it with `world.has`, or write single fields through `world.storage`.

```ts
// 0.10: left the material unchanged
world.add(eid, MeshMaterial, handle);
```

```ts
// 0.10.1: the entity draws with the new material
world.add(eid, MeshMaterial, handle);
// to ensure presence without resetting
if (!world.has(eid, MeshMaterial)) world.add(eid, MeshMaterial);
```

### CPU-only ticks clear field marks

A successful CPU-only `World.tick` now clears field-change marks before returning, as `World.step` already does. Read marks in a system during the tick, or record changes in your own state rather than inspecting dirty bits after return. GPU worlds keep marks for the next frame upload.

### Transform runtime records track scale claims

`TransformRuntime` gains `scaleClaims: Set<number>`. Code constructing a replacement runtime record must initialize it with `new Set<number>()`; normal `world.resource(TransformRuntime)` creation supplies it. Existing two-argument `claimTransformPose` calls keep deriving scale from `Transform`.

## Testing

### Optional Playwright peer requires 1.65.1

If your project installs Playwright for browser checks or publishing verification, update it to `^1.65.1` and run `bunx playwright install chromium` to install its matching browser. Projects without Playwright do not need to add it unless they use a command that requires it.

### Captures use the rendered target's own size

`captureFrame` now accepts any canvas backing size instead of refusing sizes other than 1280×720. Remove capture-only resizes or writes to `CAPTURE_CONTRACT`; read the actual size from the returned capture. `CAPTURE_CONTRACT` still declares the fixed viewport size and device scale for fixtures.

`Capture.identity` from both `captureFrame` and `captureTexture` no longer includes `deviceScale`. Use its `width`, `height`, `surface` and `encoding` to identify the rendered target. For page screenshots, set the viewport and device scale in the browser driver; a target's backing size does not declare the page's device scale.

### Readbacks refuse after a GPU error

`captureFrame` on a bound canvas, `captureTexture`, `probeTexture` and `probeBuffer` now reject once the world's device has stopped on a GPU error, naming that first error, instead of returning contents from before the failed frame. Fix the error the rejection names; a check that provokes a GPU error expects the rejection rather than reading the returned bytes.
