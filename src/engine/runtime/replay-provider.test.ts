import { expect, test } from "bun:test";
import { installedDawn, qualifiesReplay } from "./replay-provider";

test("qualification follows owned GPU providers, not the presence of a host marker", () => {
    const dawn = {} as GPU;
    const cef = {} as GPU;
    const unknown = {} as GPU;
    installedDawn.add(dawn);
    const previous = Object.getOwnPropertyDescriptor(globalThis, "__shallotCefGpu");
    Object.defineProperty(globalThis, "__shallotCefGpu", { configurable: true, value: cef });
    try {
        expect(qualifiesReplay(dawn)).toBe(true);
        expect(qualifiesReplay(cef)).toBe(true);
        expect(qualifiesReplay(unknown)).toBe(false);
    } finally {
        if (previous) Object.defineProperty(globalThis, "__shallotCefGpu", previous);
        else Reflect.deleteProperty(globalThis, "__shallotCefGpu");
    }
});
