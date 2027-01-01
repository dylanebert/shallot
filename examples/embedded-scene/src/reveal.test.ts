import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import type { World } from "@dylanebert/shallot";
import { type HostFrame, mountHost } from "./host";
import { revealAfterFirstFrame } from "./reveal";

const styles = readFileSync(new URL("./style.css", import.meta.url), "utf8");
function themeColor(token: string): string {
    const value = styles.match(new RegExp(`--${token}:\\s*(#[\\da-fA-F]{6});`))?.[1];
    if (!value) throw new Error(`Missing --${token} theme token`);
    return value;
}

type FakeElement = {
    className: string;
    role: string;
    textContent: string | null;
    parent: FakeElement | null;
    children: FakeElement[];
    style: { setProperty(name: string, value: string): void };
    innerHTML: string;
    classList: { add(name: string): void };
    setAttribute(name: string, value: string): void;
    appendChild(child: FakeElement): FakeElement;
    querySelector(selector: string): FakeElement | null;
};

function contrast(foreground: string, background: string): number {
    const luminance = (hex: string) => {
        const channels = [1, 3, 5].map(
            (offset) => Number.parseInt(hex.slice(offset, offset + 2), 16) / 255,
        );
        const linear = channels.map((channel) =>
            channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4,
        );
        return 0.2126 * linear[0]! + 0.7152 * linear[1]! + 0.0722 * linear[2]!;
    };
    const light = Math.max(luminance(foreground), luminance(background));
    const dark = Math.min(luminance(foreground), luminance(background));
    return (light + 0.05) / (dark + 0.05);
}

function fakeElement(): FakeElement {
    const element: FakeElement = {
        className: "",
        role: "",
        textContent: "",
        parent: null,
        children: [],
        style: { setProperty() {} },
        innerHTML: "",
        classList: { add() {} },
        setAttribute(name, value) {
            if (name === "role") element.role = value;
        },
        appendChild(child) {
            child.parent = element;
            element.children.push(child);
            return child;
        },
        querySelector(selector) {
            return selector === ".frame-error"
                ? (element.children.find((child) => child.className === "frame-error") ?? null)
                : null;
        },
    };
    return element;
}

test("a missing device on the first stepped frame leaves a readable alert inside its scene frame, with at least 4.5:1 contrast", async () => {
    const errorContrast = contrast(themeColor("frame-error"), themeColor("frame-bg"));
    const app = fakeElement();
    const frame = fakeElement();
    const canvas = fakeElement();
    frame.appendChild(canvas);
    app.querySelector = (selector) =>
        selector === "#frame" ? frame : selector === "#scene" ? canvas : null;
    const fakeDocument = {
        documentElement: { style: { setProperty() {} } },
        querySelector: (selector: string) => (selector === "#app" ? app : null),
        createElement: () => fakeElement(),
    };
    const previousDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
    const previousConsoleError = console.error;
    let errorReported: unknown;
    let loadingError: unknown;
    let errorLine: FakeElement | null = null;

    try {
        Object.defineProperty(globalThis, "document", {
            configurable: true,
            writable: true,
            value: fakeDocument,
        });
        console.error = (...args: unknown[]) => {
            errorReported = args[0];
        };
        const host = mountHost();
        const plugin = revealAfterFirstFrame(host, {
            error(error) {
                loadingError = error;
            },
        });
        const system = plugin.systems?.[0];
        const noDevice = {
            onFrameSubmit(callback: () => void) {
                callback();
            },
        } as unknown as World;
        system?.update?.(noDevice);
        await Promise.resolve();
        errorLine = frame.querySelector(".frame-error");
    } finally {
        console.error = previousConsoleError;
        if (previousDocument) Object.defineProperty(globalThis, "document", previousDocument);
        else Reflect.deleteProperty(globalThis, "document");
    }

    const readable = Boolean(
        errorReported instanceof Error &&
            loadingError === errorReported &&
            errorLine?.parent === frame &&
            errorLine.role === "alert" &&
            errorLine.textContent?.includes("first frame had no WebGPU device"),
    );
    expect(readable, "missing-device failure renders an alert line in the scene frame").toBe(true);
    expect(
        errorContrast,
        "frame error ink meets 4.5:1 contrast against the frame background",
    ).toBeGreaterThanOrEqual(4.5);
});

test("the canvas appears only once the first draw has completed, and not after disposal", async () => {
    for (const disposed of [false, true]) {
        let revealed = 0;
        let complete!: () => void;
        let submit!: () => void;
        const frameFence = new Promise<void>((resolve) => {
            complete = resolve;
        });
        const plugin = revealAfterFirstFrame(
            { reveal: () => void revealed++ } as unknown as HostFrame,
            {},
        );
        const world = {
            frameFence,
            onFrameSubmit(callback: () => void) {
                submit = callback;
            },
        } as unknown as World;
        plugin.systems![0]!.update!(world);
        submit();
        await Promise.resolve();
        expect(revealed).toBe(0);
        if (disposed) plugin.dispose!(world);
        complete();
        await frameFence;
        await Promise.resolve();
        expect(revealed).toBe(disposed ? 0 : 1);
    }
});
