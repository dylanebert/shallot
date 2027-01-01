import { afterEach, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import { holdFrames, pipelineWarnings } from "./testing";

const names = ["window", "document", "reportError"] as const;
const plain = names.map((name) => Object.getOwnPropertyDescriptor(globalThis, name));
afterEach(() => {
    names.forEach((name, i) => {
        if (plain[i]) Object.defineProperty(globalThis, name, plain[i]);
        else Reflect.deleteProperty(globalThis, name);
    });
});

/** A page whose script runs here, over a window that draws a frame when told to. */
function fakePage() {
    const frames = new Map<number, (time: number) => void>();
    let handle = 0;
    const page = { ready: false, loading: false, errors: [] as unknown[] };
    const window = {
        requestAnimationFrame(callback: (time: number) => void) {
            frames.set(++handle, callback);
            return handle;
        },
        cancelAnimationFrame: (id: number) => void frames.delete(id),
    } as Record<string, unknown> & {
        requestAnimationFrame(callback: (time: number) => void): number;
        cancelAnimationFrame(id: number): void;
    };
    const document = {
        querySelector: (selector: string) =>
            (selector === "[data-shallot-loading]" ? page.loading : page.ready) ? {} : null,
    };
    Object.assign(globalThis, {
        window,
        document,
        reportError: (error: unknown) => page.errors.push(error),
    });
    /** Runs a function as Playwright does, from its source and with its argument alone. */
    const inPage = (script: (argument: never) => unknown, argument: unknown) =>
        new Function("argument", `return (${script})(argument)`)(argument);
    return Object.assign(page, {
        window,
        addInitScript: async (script: () => unknown, argument: unknown) =>
            inPage(script, argument),
        evaluate: async (script: () => unknown, argument: unknown) => inPage(script, argument),
        /** Draws until nothing has asked for a frame. */
        async draw(until: Promise<unknown>) {
            let done = false;
            void until.finally(() => {
                done = true;
            });
            for (let i = 0; i < 20 && !done; i++) {
                const due = [...frames];
                frames.clear();
                for (const [, callback] of due) callback(i);
                await Bun.sleep(1);
            }
            expect(done, "the run ended").toBe(true);
            return until;
        },
        waiting: () => frames.size,
    });
}

test("frames run freely until the page is ready and its loading screen gone, then only when run", async () => {
    for (const ready of ["button", () => document.querySelector("button") !== null]) {
        const page = Object.assign(fakePage(), { loading: true });
        const held = await holdFrames(page as never, ready);
        const { window } = page;
        const ran: string[] = [];
        const ask = (name: string) => window.requestAnimationFrame(() => void ran.push(name));
        ask("loading");
        page.ready = true;
        ask("handing off");
        expect(page.waiting()).toBe(2);
        await page.draw(Bun.sleep(1));
        page.loading = false;
        ask("held");
        // Once holding, it stays so.
        page.ready = false;
        ask("held too");
        expect(page.waiting()).toBe(0);
        await page.draw(held.run());
        expect(ran).toEqual(["loading", "handing off", "held", "held too"]);
    }
});

test("a held frame runs what was due, without what it cancels or asks for, and past an error", async () => {
    const page = Object.assign(fakePage(), { ready: true });
    const held = await holdFrames(page as never, "button");
    const { window } = page;
    const ran: unknown[] = [];
    let canceled = 0;
    const loop = () => {
        ran.push("loop");
        window.cancelAnimationFrame(canceled);
        window.requestAnimationFrame(loop);
    };
    window.requestAnimationFrame(loop);
    canceled = window.requestAnimationFrame(() => ran.push("canceled"));
    const error = new Error("a callback's own");
    window.requestAnimationFrame(() => {
        throw error;
    });
    window.requestAnimationFrame(() => ran.push("after"));
    await page.draw(held.run());
    expect(ran.splice(0)).toEqual(["loop", "after"]);
    expect(page.errors).toEqual([error]);
    await page.draw(held.run(3));
    expect(ran).toEqual(["loop", "loop", "loop"]);
});

const late =
    '[shallot] Pipeline "sky" owned by "Sky" was created after the precompile drain. Create it in warm.';
const message = (text: string, type = "warning") => ({ type: () => type, text: () => text });
const others = [message(late, "log"), message("[shallot] Pipeline cache"), message("unrelated")];

test("a page fails on each late pipeline it warned of, and on nothing else, until its test ends", async () => {
    const context = new EventEmitter();
    const page = { context: () => context } as never;
    await pipelineWarnings.page({ page }, async () => {
        for (const other of others) context.emit("console", other);
    });
    await expect(
        pipelineWarnings.page({ page }, async () => {
            context.emit("console", message(late));
            context.emit("console", message(late));
        }),
    ).rejects.toThrow(new Error(`${late}\n${late}`));
    expect(context.listenerCount("console")).toBe(0);
});

test("a browser's own pages and contexts are watched once each, and the rest of it works as it did", async () => {
    const contexts: EventEmitter[] = [];
    const open = () => {
        const context = new EventEmitter();
        contexts.push(context);
        return context;
    };
    class Browser {
        _version = "1";
        async newContext() {
            return open();
        }
        async newPage() {
            const context = open();
            return { context: () => context };
        }
        version() {
            return this._version;
        }
        connected = true;
    }
    const browser = new Browser() as never;
    await expect(
        pipelineWarnings.browser({ browser }, async (guarded) => {
            expect(guarded.version()).toBe("1");
            expect((guarded as unknown as Browser).connected).toBe(true);
            await guarded.newContext();
            await guarded.newPage();
            for (const context of contexts) {
                context.emit("console", message(late));
                for (const other of others) context.emit("console", other);
            }
            contexts[0]!.emit("close");
        }),
    ).rejects.toThrow(new Error(`${late}\n${late}`));
    expect(contexts.map((context) => context.listenerCount("close"))).toEqual([0, 1]);
    expect(contexts[1]!.listenerCount("console")).toBe(0);
});
