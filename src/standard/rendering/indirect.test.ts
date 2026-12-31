import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { World } from "../../engine";
import {
    type IndirectLightSource,
    indirectLightSources,
    registerIndirectLightSource,
    sealIndirectLightSources,
} from "./indirect";

setDefaultTimeout(TIMEOUT.cheap);

test("a source registers once by name until standard warms, and each one changes the sum", () => {
    const world = new World();
    const source = (() => {}) as unknown as IndirectLightSource;
    const ambient = indirectLightSources(world);
    expect(indirectLightSources(world)).toBe(ambient);
    registerIndirectLightSource(world, "sky", source);
    const sum = indirectLightSources(world);
    expect(sum).not.toBe(ambient);
    registerIndirectLightSource(world, "sky", source);
    expect(indirectLightSources(world)).toBe(sum);
    expect(() => registerIndirectLightSource(world, "", source)).toThrow(
        "indirect-light source name must not be empty",
    );
    expect(() =>
        registerIndirectLightSource(world, "sky", (() => {}) as unknown as IndirectLightSource),
    ).toThrow('indirect-light source "sky" is already registered');
    sealIndirectLightSources(world);
    registerIndirectLightSource(world, "sky", source);
    expect(() => registerIndirectLightSource(world, "late", source)).toThrow(
        'indirect-light source registration is closed after standard warm: "late"',
    );
});
