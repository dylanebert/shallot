import { expect, test } from "bun:test";
import * as d from "typegpu/data";
import type { Mesh } from "../../core/mesh";
import type { World } from "../../engine";
import { type MaterialType, materialType } from "./material-type";
import { compileMaterial, meshStreamMask } from "./pipelines";

const colorOnly = materialType({
    name: "ColorStreamKey",
    parameters: d.struct({ unused: d.u32 }),
    defaults: { unused: 0 },
    fragmentInputs: { color: true },
    fragment: (ctx) => {
        "use gpu";
        return ctx.color;
    },
});
test("stream specialization retains physical addressing but collapses unconsumed layouts to zero", () => {
    const mesh = (streams?: Mesh["streams"]) => ({ streams }) as Mesh;
    expect(meshStreamMask(colorOnly, mesh())).toBe(0);
    expect(meshStreamMask(colorOnly, mesh({ uv1: true, tangent: true }))).toBe(0);
    expect(meshStreamMask(colorOnly, mesh({ color: true }))).toBe(4);
    expect(meshStreamMask(colorOnly, mesh({ uv1: true, tangent: true, color: true }))).toBe(7);
    expect(
        meshStreamMask(
            { ...colorOnly, fragmentInputs: undefined },
            mesh({ uv1: true, tangent: true, color: true }),
        ),
    ).toBe(0);
});
test("the inter-stage budget counts and names only the inputs a pipeline takes", () => {
    const refusal = (over: Partial<MaterialType>, limit: number, cull = 0, mask = 0) => {
        const world = {
            gpu: { device: { limits: { maxInterStageShaderVariables: limit } } },
        } as unknown as World;
        const surface = { ...colorOnly, ...over } as MaterialType;
        return () => compileMaterial(world, surface, 0, cull, mask);
    };
    const says = (count: number, fields: string, limit: number) =>
        `standard: material "${colorOnly.name}" uses ${count} inter-stage variables (${fields}); device.limits.maxInterStageShaderVariables is ${limit}`;
    const streams = { fragmentInputs: { uv1: true, color: true, tangent: true } } as const;
    expect(refusal(streams, 9, 0, 7)).toThrow(
        says(10, "7 engine, uv1, tangent, color, 0 varyings", 9),
    );
    expect(refusal({ fragmentInputs: { uv: true, localPos: true } }, 8)).toThrow(
        says(9, "7 engine, uv, localPos, 0 varyings", 8),
    );
    expect(refusal({ fragmentInputs: {}, varyings: { a: d.f32 } as never }, 8, 1)).toThrow(
        says(9, "7 engine, 1 varyings, frontFacing", 8),
    );
});
