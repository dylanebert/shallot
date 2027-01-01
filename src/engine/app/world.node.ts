import { afterEach, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { createTestGpuApp as createApp, disposeGpuApps } from "../../../scripts/gpu.fixture";
import { component } from "../ecs";

setDefaultTimeout(TIMEOUT.node);

import { Meshes } from "../../core/mesh";
import { Images, registerImage } from "../../core/rendering";
import { GlobalTransformHistory } from "../../core/rendering/global-transform";
import { GlobalTransform, Transform } from "../../core/transform";
import { drawLine, Gizmo, GizmoAsset, LinesPlugin, registerGizmo } from "../../extras/lines";
import { segmentState } from "../../extras/lines/segments";
import { Sprite, SpritePlugin } from "../../extras/sprite";
import { SpriteSource } from "../../extras/sprite/material";
import {
    Content,
    Fonts,
    internText,
    registerFont,
    Text,
    TextPlugin,
    textStateKey,
} from "../../extras/text";
import { isolationFont } from "../../extras/text/font.fixture";
import { Draws } from "../../standard/rendering";
import { f32, probeBuffer, Time, type World } from "../index";
import "../../standard";

import { setupGlobals } from "@dylanebert/shallot/webgpu";

await setupGlobals();

const apps: Awaited<ReturnType<typeof createApp>>[] = [];

afterEach(() => disposeGpuApps(apps.splice(0)));

const CompositionValue = { value: f32 };
const CompositionPlugin = {
    name: "InterleavedCompositionProbe",
    recovery: "stateless" as const,
    components: [component("CompositionValue", CompositionValue)],
    systems: [
        {
            group: "fixed" as const,
            update(world: World) {
                const values = world.storage(CompositionValue).value;
                for (const eid of world.query([CompositionValue])) {
                    values.set(eid, values.get(eid) + 1);
                }
            },
        },
    ],
    initialize(world: World) {
        const eid = world.create();
        world.add(eid, CompositionValue);
    },
};

test("CPU-only and default-rendered worlds step interleaved without sharing fields or acquiring for CPU", async () => {
    const gpu = navigator.gpu;
    let adapterRequests = 0;
    const trackedGpu = new Proxy(gpu, {
        get(target, key) {
            if (key === "requestAdapter") {
                return (...args: Parameters<GPU["requestAdapter"]>) => {
                    adapterRequests++;
                    return target.requestAdapter(...args);
                };
            }
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        },
    });
    const descriptor = Object.getOwnPropertyDescriptor(navigator, "gpu");
    Object.defineProperty(navigator, "gpu", { configurable: true, value: trackedGpu });
    try {
        const cpu = await createApp({ defaults: false, plugins: [CompositionPlugin] });
        apps.push(cpu);
        expect(adapterRequests).toBe(0);
        expect(() => cpu.world.gpu).toThrow("no enabled plugin declares a GPU requirement");

        const rendered = await createApp({ plugins: [CompositionPlugin] });
        apps.push(rendered);
        expect(adapterRequests).toBe(1);
        expect(rendered.world.gpu).toBeDefined();

        cpu.world.step(Time.FIXED_DT);
        rendered.world.step(Time.FIXED_DT);
        cpu.world.step(Time.FIXED_DT);
        const cpuStorage = cpu.world.storage(CompositionValue).value;
        const renderedStorage = rendered.world.storage(CompositionValue).value;
        const cpuEid = [...cpu.world.query([CompositionValue])][0]!;
        const renderedEid = [...rendered.world.query([CompositionValue])][0]!;
        expect(cpuEid).toBe(renderedEid);
        expect(cpuStorage.column).not.toBe(renderedStorage.column);
        expect(cpuStorage.get(cpuEid)).toBe(2);
        expect(renderedStorage.get(renderedEid)).toBe(1);

        rendered.world.step(Time.FIXED_DT);
        expect(cpuStorage.get(cpuEid)).toBe(2);
        expect(renderedStorage.get(renderedEid)).toBe(2);
    } finally {
        if (descriptor) Object.defineProperty(navigator, "gpu", descriptor);
        else Reflect.deleteProperty(navigator, "gpu");
    }
});

const OWNERSHIP_FONT = `data:font/ttf;base64,${Buffer.from(isolationFont()).toString("base64")}`;

async function composition(seed: string, offset: number) {
    const app = await createApp({
        plugins: [TextPlugin, SpritePlugin, LinesPlugin],
        setup(world) {
            const font = registerFont(world, OWNERSHIP_FONT);
            const image = registerImage(world, new Blob([], { type: "image/png" }));
            const content = internText(world, seed === "first" ? "isolation" : "salt");
            const label = world.create();
            world.add(label, Transform, { translation: [offset, 1, 0, 0] });
            world.add(label, Text, { content, font });
            const sprite = world.create();
            world.add(sprite, Transform, { translation: [offset, 2, 0, 0] });
            world.add(sprite, Sprite, { image });
            const line = world.create();
            world.add(line, Transform, { translation: [offset, 0, 0, 0] });
            const asset = new GizmoAsset();
            drawLine(asset, [0, 0, 0], [1, 1, 1], 0xffffff);
            world.add(line, Gizmo, { handle: registerGizmo(world, asset) });
        },
    });
    apps.push(app);
    console.info(
        `ownership ${seed} adapter: ${app.world.gpu.adapter.class} (${app.world.gpu.adapter.identity})`,
    );
    return app;
}

async function compositionFrame(world: World, offset: number, frame: number) {
    const transform = world.storage(Transform);
    for (const eid of world.query([Transform])) transform.translation.x.set(eid, offset + frame);
    drawLine(world, [offset, frame, 0], [offset + 1, frame + 1, 1], 0xffcc44);
    world.step(Time.FIXED_DT);
    const fields = [...world.query([Transform])].map((eid) => ({
        eid,
        pos: Array.from(transform.translation.read(eid, new Float32Array(4))),
        global: Array.from(
            world.storage(GlobalTransform).translation.read(eid, new Float32Array(4)),
        ),
        text: world.has(eid, Text) ? world.storage(Text).content.get(eid) : null,
        sprite: world.has(eid, Sprite) ? world.storage(Sprite).image.get(eid) : null,
    }));
    const buffers: Record<string, number[]> = {};
    for (const [name, buffer] of [
        ["global-transform", world.resource(GlobalTransformHistory).current!.buffer],
        ["textGlyphs", world.gpu.root.unwrap(world.resource(textStateKey).glyphBuf!)],
        ["sprite-material", world.resource(SpriteSource).table.buffer],
        ["lineSegments", world.gpu.root.unwrap(segmentState(world).buffer!)],
    ] as const) {
        const probe = await probeBuffer(world, buffer, { size: Math.min(buffer.size, 2048) });
        buffers[name] = Array.from(new Uint8Array(probe.bytes));
    }
    return {
        fields,
        fonts: [...world.resource(Fonts)].map((entry) => entry.name),
        content: [...world.resource(Content)].map((entry) => entry.name),
        images: [...world.resource(Images)].map((entry) => entry.name),
        meshes: [...world.resource(Meshes)].map((entry) => entry.name),
        draws: [...world.resource(Draws)].map((entry) => entry.name),
        buffers,
    };
}

test("interleaved default worlds with text, sprite and lines equal each world stepped alone in fields, names and GPU bytes", async () => {
    const soloA = await composition("first", 10);
    const a = [];
    for (let i = 0; i < 3; i++) a.push(await compositionFrame(soloA.world, 10, i));
    await disposeGpuApps([soloA]);
    const soloB = await composition("second", 30);
    const b = [];
    for (let i = 0; i < 3; i++) b.push(await compositionFrame(soloB.world, 30, i));
    await disposeGpuApps([soloB]);
    const first = await composition("first", 10);
    const second = await composition("second", 30);
    for (let i = 0; i < 3; i++) {
        second.world.storage(Transform);
        expect(await compositionFrame(first.world, 10, i)).toEqual(a[i]);
        first.world.storage(Transform);
        expect(await compositionFrame(second.world, 30, i)).toEqual(b[i]);
    }
});
