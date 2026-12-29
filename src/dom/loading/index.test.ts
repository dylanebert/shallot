import { expect, test } from "bun:test";
import * as engine from "../../engine";
import { UnsupportedError } from "../../engine";
import { requestGPU } from "../../engine/runtime/gpu";
import { shallotDark } from "./index";

for (const [kind, heading] of [
    ["validation", "Something went wrong"],
    ["out-of-memory", "GPU memory exhausted"],
    ["internal", "GPU interrupted"],
    ["device-lost", "GPU interrupted"],
] as const) {
    test(`loading renders ${kind} by class`, () => {
        withDocument((body) => {
            const screen = shallotDark();
            screen.show();
            screen.error?.(new engine.GpuError(kind, "controlled failure"));
            const card = body.children[0]!.children[0]!;
            expect(card.children[0]!.innerHTML).toContain(heading);
            if (kind !== "validation") {
                expect(card.children[0]!.style.cssText).toContain("color: #d49560");
                expect(text(card)).toContain(
                    kind === "out-of-memory"
                        ? "Close other tabs or apps using the GPU, then reload."
                        : "Reload to try again.",
                );
            }
        });
    });
}

class Element {
    style = { cssText: "", width: "", transition: "", opacity: "", background: "" };
    children: Element[] = [];
    textContent = "";
    innerHTML = "";
    isConnected = false;
    parentElement: Element | null = null;
    attributes = new Map<string, string>();
    addEventListener(): void {}
    setAttribute(name: string, value: string): void {
        this.attributes.set(name, value);
    }
    hasAttribute(name: string): boolean {
        return this.attributes.has(name);
    }
    appendChild(child: Element): Element {
        this.children.push(child);
        child.parentElement = this;
        child.isConnected = true;
        return child;
    }
    insertBefore(child: Element, before: Element | null): Element {
        const index = before ? this.children.indexOf(before) : -1;
        if (index < 0) this.children.push(child);
        else this.children.splice(index, 0, child);
        child.isConnected = true;
        return child;
    }
    replaceChildren(...children: Element[]): void {
        this.children = children;
    }
    querySelector(selector: string): Element | null {
        if (selector !== "[data-shallot-bootstrap]") return null;
        for (const child of this.children) {
            if (child.hasAttribute("data-shallot-bootstrap")) return child;
            const match = child.querySelector(selector);
            if (match) return match;
        }
        return null;
    }
    remove(): void {
        if (this.parentElement)
            this.parentElement.children = this.parentElement.children.filter(
                (child) => child !== this,
            );
        this.isConnected = false;
    }
}

function text(element: Element): string {
    return element.textContent + element.children.map(text).join("");
}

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

function withDocument(run: (body: Element) => void): void {
    const previous = globalThis.document;
    const previousStyle = globalThis.getComputedStyle;
    const previousCancel = globalThis.cancelAnimationFrame;
    globalThis.cancelAnimationFrame = () => {};
    const body = new Element();
    const fake = {
        body,
        createElement: () => new Element(),
        querySelector: body.querySelector.bind(body),
    } as unknown as Document;
    Object.defineProperty(globalThis, "document", { configurable: true, value: fake });
    Object.defineProperty(globalThis, "getComputedStyle", {
        configurable: true,
        value: () => ({ position: "static" }),
    });
    try {
        run(body);
    } finally {
        if (previousCancel) globalThis.cancelAnimationFrame = previousCancel;
        else Reflect.deleteProperty(globalThis, "cancelAnimationFrame");
        if (previous)
            Object.defineProperty(globalThis, "document", { configurable: true, value: previous });
        else Reflect.deleteProperty(globalThis, "document");
        if (previousStyle)
            Object.defineProperty(globalThis, "getComputedStyle", {
                configurable: true,
                value: previousStyle,
            });
        else Reflect.deleteProperty(globalThis, "getComputedStyle");
    }
}

test("dark loading preserves progress colors, readable notices and errors, and cleans up", () => {
    withDocument((body) => {
        const themes = [
            {
                screen: shallotDark(),
                overlay: "#141210",
                track: "#1c1917",
                bar: "#d49560",
                muted: "#a08c78",
                surface: "#1c1917",
                text: "#f0e6d6",
                amber: "#d49560",
            },
        ] as const;
        for (const theme of themes) {
            const cleanup = theme.screen.show();
            const overlay = body.children.at(-1)!;
            expect(overlay.style.cssText).toContain("background: #141210");
            theme.screen.update(0.4);
            const content = overlay.children[0]!;
            const track = content.children[0]!;
            expect(track.style.cssText).toContain(`background: ${theme.track}`);
            expect(track.children[0]!.style.cssText).toContain(`background: ${theme.bar}`);
            expect(track.children[0]!.style.width).toBe("40%");

            const progressChildren = content.children.length;
            theme.screen.notice?.({ class: "unidentified", identity: "unidentified" });
            expect(content.children).toHaveLength(progressChildren);

            theme.screen.notice?.({ class: "fallback", identity: "test adapter" });
            expect(content.children).toHaveLength(progressChildren + 1);
            const notice = content.children.at(-1)!;
            expect(notice.textContent).toBe("fallback adapter: test adapter");
            expect(notice.style.cssText).toContain(
                `color:${theme.muted};background:${theme.surface};`,
            );
            expect(contrast(theme.muted, theme.surface)).toBeGreaterThanOrEqual(4.5);

            theme.screen.error?.(new Error("scene preparation failed"));
            const card = overlay.children[0]!;
            expect(text(card)).toContain("scene preparation failed");
            expect(card.style.background).toBe(theme.overlay);
            expect(card.children[1]!.style.cssText).toContain(`color: ${theme.text};`);
            expect(contrast(theme.text, theme.overlay)).toBeGreaterThanOrEqual(4.5);

            theme.screen.error?.(
                new UnsupportedError("WebGPU is unavailable", ["timestamp-query"]),
            );
            const unsupported = overlay.children[0]!;
            expect(text(unsupported.children[1]!)).toContain("WebGPU is unavailable");
            expect(unsupported.style.background).toBe(theme.overlay);
            expect(unsupported.children[0]!.style.cssText).toContain(`color: ${theme.amber};`);
            expect(contrast(theme.amber, theme.overlay)).toBeGreaterThanOrEqual(4.5);
            cleanup?.();
            expect(body.children).toHaveLength(0);
        }
    });
});

test("default loading takes over the page bootstrap", () => {
    withDocument((body) => {
        const bootstrap = body.appendChild(new Element());
        bootstrap.setAttribute("data-shallot-bootstrap", "");
        const cleanup = shallotDark().show();
        expect(bootstrap.isConnected).toBe(false);
        cleanup?.();
    });
});

test("loading in a custom container leaves the page bootstrap alone", () => {
    withDocument((body) => {
        const pageBootstrap = body.appendChild(new Element());
        pageBootstrap.setAttribute("data-shallot-bootstrap", "");
        const container = body.appendChild(new Element());
        const bootstrap = container.appendChild(new Element());
        bootstrap.setAttribute("data-shallot-bootstrap", "");
        const cleanup = shallotDark({ container: container as unknown as HTMLElement }).show();
        expect(bootstrap.isConnected).toBe(false);
        expect(pageBootstrap.isConnected).toBe(true);
        cleanup?.();
    });
});

test("loading takes over only the host bootstrap explicitly assigned to it", () => {
    withDocument((body) => {
        const bootstrap = body.appendChild(new Element());
        const embeddedSurface = body.appendChild(new Element());
        embeddedSurface.setAttribute("data-shallot-bootstrap", "");
        const screen = shallotDark({ bootstrap: bootstrap as unknown as HTMLElement });

        const cleanup = screen.show();

        expect(bootstrap.isConnected).toBe(false);
        expect(embeddedSurface.isConnected).toBe(true);
        cleanup?.();
    });
});

test("the standard failure screen shows the no-adapter remedy", async () => {
    const previous = Object.getOwnPropertyDescriptor(navigator, "gpu");
    Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: { requestAdapter: async () => null },
    });
    let refusal: unknown;
    try {
        refusal = await requestGPU().then(
            () => undefined,
            (error) => error,
        );
    } finally {
        if (previous) Object.defineProperty(navigator, "gpu", previous);
        else Reflect.deleteProperty(navigator, "gpu");
    }

    expect(refusal).toBeInstanceOf(UnsupportedError);
    withDocument((body) => {
        const screen = shallotDark();
        const cleanup = screen.show();
        screen.error?.(refusal);
        const overlay = body.children[0]!;
        expect(text(overlay)).toContain(
            "Use a supported Dawn backend; on Linux without a GPU, install a software Vulkan driver such as mesa-vulkan-drivers.",
        );
        expect(overlay.children[0]!.children[2]!.children[0]!.innerHTML).toContain(
            "WebGPU not supported.",
        );
        cleanup?.();
    });
});

test("the standard loading screen can show a startup error after progress cleanup", () => {
    withDocument((body) => {
        const screen = shallotDark();
        screen.show()?.();
        screen.error?.(new Error("GPU device lost unknown: startup loss"));

        expect(body.children).toHaveLength(1);
        expect(text(body.children[0]!)).toContain("GPU device lost unknown: startup loss");
    });
});

test("the standard overlay carries data-shallot-loading, before and after progress cleanup", () => {
    withDocument((body) => {
        const screen = shallotDark();
        const cleanup = screen.show();
        expect(body.children[0]!.hasAttribute("data-shallot-loading")).toBe(true);
        cleanup?.();
        screen.error?.(new Error("late failure"));
        expect(body.children[0]!.hasAttribute("data-shallot-loading")).toBe(true);
    });
});

test("the shallot-branded dark loading screen keeps its established opaque background", () => {
    withDocument((body) => {
        const cleanup = shallotDark().show();
        expect(body.children[0]!.style.cssText).toContain("background: #141210");
        cleanup?.();
    });
});
