---
name: shallot
description: Learn a Shallot project's API from the installed package and check its work.
---

# Shallot project

Start with this project's entry, plugins and tests. In `minimal`, `index.html` loads `src/main.ts`, which calls `runApp`. Use `bunx shallot create --help` to find the closest example. In `node_modules/@dylanebert/shallot/`, see `examples/` for working code and tests and `src/` for API documentation.

The web build supplies its default loading screen. For a custom built-in screen or HTML overlay, import `shallotDark` or `mountOverlay` from `@dylanebert/shallot/dom`. Mount HTML UI in a game plugin's system `setup` and include that plugin in `runApp({ plugins: [...] })`; see `examples/hud`. If UI steps or restores the world, mount it after `await runApp` instead; see `examples/physics`.

## Testing

While iterating, run only the cheapest check that can catch the defect:

- State: use `*.test.ts` if the result is observable without a GPU
- GPU output: use `*.gpu.test.ts` for buffer or texture readback. Headless GPU tests need the `webgpu` peer
- Run the game without a window: install `webgpu` with `bun add webgpu`, then run `bunx shallot dev --target headless`. It runs `src/main.ts` from source under Bun; stop with Ctrl+C. See `bunx shallot dev --help` for Windows
- Full renderer or physics setup: use `*.node.ts`. For headless frame capture, see the package's `examples/materials/src/quantized.node.ts`
- Only for behavior that requires the built page, such as input focus or canvas presentation, run `bunx playwright test <file>`. Playwright runs tests in Node, which cannot load the engine's TypeScript: import only `@dylanebert/shallot/testing` and types (`import type`), and read other engine values in the page

Run any Bun test with `bun test ./<file>`. Before you finish, run `bun check` once, and `bun test` once if the project has `*.test.ts` files, since it fails when it finds none; use `bun run typecheck` instead of `bun check` if the project defines it. `bun test` includes GPU tests but not `*.node.ts` or browser tests. See `.github/workflows/test.yml` for what CI runs.

## Publishing

Before publishing, read `bunx shallot publish --help`. Commit the destination and dependency changes in `package.json`. Set a destination by hand only if the person intends to update that site or server. Never commit credentials or put secrets in client code, public files or source maps. Confirm with the person before deleting a deployment.
