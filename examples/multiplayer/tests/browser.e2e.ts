import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { holdFrames, pipelineWarnings } from "@dylanebert/shallot/testing";
import { expect, type Locator, type Page, test } from "playwright/test";

test.use(pipelineWarnings);
// A software adapter's frame costs by the pixel, so only a subject whose claim is a layout sets a larger size.
test.use({ viewport: { width: 320, height: 180 } });
type EdgePlacement = { fixed: number[]; rendered: number[]; returns: number };
type State = {
    latency?: number;
    loss?: number;
    slot: number;
    confirmed: number;
    tick: number;
    position: number[];
    camera: { position: number[]; direction: number[] };
    remote: number[];
    yaw: number;
    network: Record<string, number | null>;
    edge?: { cube: EdgePlacement; walker: EdgePlacement };
    aimedCube: number;
    cubes: {
        seat: number;
        lastSeat: number;
        pose: number[];
        lit: number;
        color: number[];
        predicted: boolean;
    }[];
    cameraSlots: number[];
};
type Game = {
    frames(count?: number): Promise<State>;
    state(): State;
    key(key: string, down: boolean): void;
    mouse(dx: number, dy: number, buttons?: boolean | number): void;
    touch(id: number, x: number, y: number, held?: boolean): void;
    cancel(id: number): void;
    avatarPixels(): Promise<number>;
    removeNetworkDiagnostics(): void;
};
declare global {
    interface Window {
        game: Game;
        ready: boolean;
    }
}
async function frames(page: Page, count = 1) {
    return page.evaluate((count) => window.game.frames(count), count);
}
// Socket prediction holds at maxAhead while stepped frames outrun the server's clock, so a
// subject times motion in client ticks, not frames.
async function ticks(page: Page, count: number) {
    const { state, end } = await page.evaluate(async (count) => {
        let state = window.game.state();
        const end = state.tick + count;
        for (let frame = 0; frame < count * 20 && state.tick < end; frame++)
            state = await window.game.frames();
        return { state, end };
    }, count);
    expect(state.tick).toBeGreaterThanOrEqual(end);
    return state;
}
const servers: ChildProcess[] = [];
test.afterEach(() => {
    for (const server of servers.splice(0)) server.kill();
});
/** Starts a Bun server on a free port, so a subject that moves the scene starts with a fresh pile. */
async function serve() {
    const server = spawn("bun", ["server.ts", "--port", "0", "--host", "127.0.0.1"], {
        cwd: import.meta.dirname + "/..",
        stdio: ["ignore", "pipe", "inherit"],
    });
    servers.push(server);
    let output = "";
    const port = await new Promise<string>((resolve, reject) => {
        server.stdout!.on("data", (chunk: Buffer) => {
            output += chunk;
            const port = /ws:\/\/localhost:(\d+)/.exec(output)?.[1];
            if (port) resolve(port);
        });
        server.on("exit", (code) => reject(new Error(`Bun server exited ${code}: ${output}`)));
    });
    return `ws://127.0.0.1:${port}`;
}
async function open(page: Page, url = "") {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(`/tests/stepped.html${url}`);
    await page.waitForFunction(() => window.ready);
    await expect.poll(async () => (await frames(page, 2)).slot).toBeGreaterThanOrEqual(0);
    return errors;
}

for (const server of [false, true]) {
    test(`F3+R saves replayable ${server ? "socket" : "in-tab"} recordings`, async ({ page }) => {
        await open(page, `?record${server ? `&server=${await serve()}` : ""}`);
        await frames(page, 10);
        await page.evaluate(() => window.game.mouse(0, 0, 1));
        const pushed = await ticks(page, 35);
        await page.evaluate(() => window.game.mouse(0, 0, 0));
        expect(pushed.cubes.some((cube) => cube.seat === 1)).toBe(true);
        expect(pushed.cubes.every((cube) => cube.predicted)).toBe(true);
        // Both topologies send yaw through the same input codec, and the in-tab recordings hold the
        // server's and client's math, so only the in-tab subject sweeps it.
        if (!server) {
            const yawCount = await page.evaluate(async () => {
                window.game.key("KeyW", true);
                window.game.touch(91, innerWidth * 0.8, innerHeight * 0.4);
                const yaws = new Set<number>();
                for (let frame = 0; frame < 600 && yaws.size <= 500; frame++) {
                    window.game.touch(91, innerWidth * 0.8 + (frame + 1) * 0.73, innerHeight * 0.4);
                    yaws.add((await window.game.frames()).yaw);
                }
                window.game.cancel(91);
                window.game.key("KeyW", false);
                return yaws.size;
            });
            expect(yawCount).toBeGreaterThan(500);
            console.log(`yaw sweep in-tab: ${yawCount} distinct angles`);
        }
        const download = page.waitForEvent("download");
        await page.keyboard.down("F3");
        await page.keyboard.press("r");
        await page.keyboard.up("F3");
        const path = await (await download).path();
        const recordings = JSON.parse(await readFile(path!, "utf8"));
        expect(recordings).toHaveLength(server ? 1 : 2);
        for (const recording of recordings) {
            expect(recording.javascript.engine).toBe("V8");
            expect(recording.javascript.version).toContain("Chrome/");
        }
        execFileSync("bun", ["tests/replay.ts", path!], { cwd: import.meta.dirname + "/.." });
    });
}

test("without record F3+R downloads nothing", async ({ page }) => {
    await open(page);
    const downloads: unknown[] = [];
    page.on("download", (download) => downloads.push(download));
    await page.keyboard.down("F3");
    await page.keyboard.press("r");
    await page.keyboard.up("F3");
    await frames(page, 3);
    expect(downloads).toEqual([]);
});

test.beforeEach(async ({ page }) => {
    const session = await page.context().newCDPSession(page);
    await session.send("Emulation.setHardwareConcurrencyOverride", { hardwareConcurrency: 1 });
});

test("an unanswered server address explains how to start the server", async ({ page }) => {
    await page.goto("/?server=ws://127.0.0.1:4432");
    await expect(
        page.getByText("No server answered at ws://127.0.0.1:4432.", { exact: false }),
    ).toBeVisible();
    await expect(
        page.getByText("bun server.ts --host 127.0.0.1 --port 3001", { exact: false }),
    ).toBeVisible();
});

for (const protocol of ["ws", "wss"]) {
    test(`an unreachable remote ${protocol} server does not recommend a local server`, async ({
        page,
    }) => {
        const address = `${protocol}://multiplayer.invalid`;
        await page.goto(`/?server=${address}`);
        await expect(
            page.getByText(`No server answered at ${address}.`, { exact: false }),
        ).toBeVisible();
        await expect(page.getByText("bun server.ts", { exact: false })).toHaveCount(0);
        await expect(
            page.getByText("Check that its server is running and reachable", { exact: false }),
        ).toBeVisible();
        await expect(page.getByText("RUNNING.md", { exact: false })).toBeVisible();
    });
}

test("a server closing before the first image explains the failed connection", async ({ page }) => {
    await page.routeWebSocket("ws://127.0.0.1:4432", (socket) => socket.close());
    await page.goto("/?server=ws://127.0.0.1:4432");
    await expect(
        page.getByText("No server answered at ws://127.0.0.1:4432.", { exact: false }),
    ).toBeVisible();
    await expect(page.getByText("RUNNING.md", { exact: false })).toBeVisible();
});

test("the camera follows the owned avatar on its first confirmed frame", async ({ page }) => {
    await page.goto("/tests/stepped.html?delayedStart");
    await page.waitForFunction(() => window.ready);
    const before = await page.evaluate(() => window.game.state());
    expect(before.confirmed).toBe(-1);
    let state = before;
    for (let frame = 0; frame < 5 && state.confirmed < 0; frame++) state = await frames(page);
    expect(state.confirmed).toBe(0);
    expect(state.slot).toBe(0);
    expect(state.camera.position[0]).toBeCloseTo(before.camera.position[0]!, 2);
    expect(state.camera.position[1]).toBeCloseTo(before.camera.position[1]!, 1);
    expect(state.camera.position[2]).toBeCloseTo(before.camera.position[2]!, 2);
    expect(state.camera.direction).toEqual(before.camera.direction);
});

test("the page entry starts its in-tab game and shared bootstrap", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    const held = await holdFrames(page, "[aria-label='Network simulator']");
    const response = await page.goto("/");
    expect(response?.status()).toBe(200);
    const entry = await readFile(new URL("../index.html", import.meta.url), "utf8");
    expect(await page.title()).toBe(/<title>(.*?)<\/title>/.exec(entry)![1]!);
    await expect(page.locator("[data-shallot-bootstrap], [data-shallot-loading]")).toHaveCount(0);
    await expect(page.locator("details[aria-label='Network simulator']")).toBeVisible();
    await held.run(15);
    expect(errors).toEqual([]);
});

test("F3 has no network section without registered network diagnostics", async ({ page }) => {
    await open(page);
    await page.keyboard.press("F3");
    const title = page.locator("[data-shallot-profile]").getByText("▸ network", { exact: true });
    await expect
        .poll(async () => {
            await frames(page);
            return title.isVisible();
        })
        .toBe(true);
    await page.evaluate(() => window.game.removeNetworkDiagnostics());
    await expect
        .poll(async () => {
            await frames(page);
            return title.isVisible();
        })
        .toBe(false);
});

for (const server of ["", "?server=ws://127.0.0.1:4431"]) {
    for (const viewport of [
        { width: 1280, height: 800 },
        { width: 390, height: 844 },
    ]) {
        test(`measured diagnostics ${server ? "Bun" : "in-tab"} at ${viewport.width}×${viewport.height}`, async ({
            page,
        }, info) => {
            await page.setViewportSize(viewport);
            const held = await holdFrames(page, () =>
                /ms$/.test(document.querySelector("[data-measured-rtt]")?.textContent ?? ""),
            );
            await page.goto(`/${server}`);
            await expect(page.locator("[data-measured-rtt]")).toHaveText(/^\d+ms$/);
            await expect(page.locator(".hud summary")).toHaveText(
                server ? /^Network\s+\d+ms$/ : /^Simulated network\s+\d+ms$/,
            );
            await page.keyboard.press("F3");
            const overlay = page.locator("[data-shallot-profile]");
            const network = overlay.getByText("▸ network", { exact: true });
            const shows = (row: Locator) =>
                expect
                    .poll(async () => {
                        await held.run();
                        return row.isVisible();
                    })
                    .toBe(true);
            await shows(network);
            await network.click();
            await shows(overlay.getByText("round trip", { exact: true }));
            await expect(overlay.getByText("time since receive", { exact: true })).toBeVisible();
            await expect
                .poll(async () => {
                    await held.run();
                    return page.evaluate(() => {
                        const label = [
                            ...document.querySelectorAll("[data-shallot-profile] span"),
                        ].find((node) => node.textContent === "round trip");
                        const measured = Number.parseFloat(
                            label?.nextElementSibling?.textContent ?? "",
                        );
                        return (
                            `${measured.toFixed(0)}ms` ===
                            document.querySelector("[data-measured-rtt]")?.textContent
                        );
                    });
                })
                .toBe(true);
            if (viewport.width === 1280) {
                const bounds = await overlay.boundingBox();
                const panel = await page
                    .locator("details[aria-label='Network simulator']")
                    .boundingBox();
                expect(
                    bounds!.x + bounds!.width <= panel!.x || bounds!.y >= panel!.y + panel!.height,
                ).toBe(true);
            }
            await page.screenshot({ path: info.outputPath("network.png") });
        });
    }
}

test("the measured in-tab round trip survives a wall-clock gap between stepped frames", async ({
    page,
}) => {
    await open(page);
    await frames(page, 25);
    const roundTrip = page.locator("[data-measured-rtt]");
    await expect(roundTrip).toHaveText("0ms");
    const state = await page.evaluate(async () => {
        const now = performance.now.bind(performance);
        performance.now = () => now() + 1500;
        try {
            return await window.game.frames();
        } finally {
            performance.now = now;
        }
    });
    expect(state.network.time_since_receive).toBeLessThan(1000);
    await expect(roundTrip).toHaveText("0ms");
});

test("in-tab faults are live, the bot is visible, and the local client predicts the cubes", async ({
    page,
}) => {
    const errors = await open(page);
    const summary = page.locator(".hud summary");
    await expect(page.getByLabel("Packet loss", { exact: true })).toBeHidden();
    await summary.click();
    await expect(page.getByLabel("Packet loss", { exact: true })).toBeVisible();
    await expect(page.locator('output[for="latency"]')).toHaveText("0ms");
    await expect(page.locator('output[for="loss"]')).toHaveText("0%");
    const latency = page.getByLabel("Round trip", { exact: true });
    // Isolate clock pacing from loss/retransmission bursts before testing live faults below.
    await latency.evaluate((input: HTMLInputElement) => {
        input.value = "100";
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const start = await frames(page, 30);
    await expect(summary).toHaveText(/Simulated network\s+100ms/);
    expect(await page.evaluate(() => window.game.avatarPixels())).toBeGreaterThan(5);
    const later = await frames(page, 60);
    // Client prediction dilates its own ticks, never the server or transport clock.
    // Confirmations advance a state, two ticks, at a time.
    expect(later.confirmed - start.confirmed).toBeGreaterThanOrEqual(58);
    expect(later.confirmed - start.confirmed).toBeLessThanOrEqual(62);

    await latency.evaluate((input: HTMLInputElement) => {
        input.value = "200";
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await expect(page.locator('output[for="latency"]')).toHaveText("200ms");
    await page.getByLabel("Packet loss", { exact: true }).evaluate((input: HTMLInputElement) => {
        input.value = "4";
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await expect(page.locator('output[for="loss"]')).toHaveText("4%");
    const configured = await frames(page);
    expect(configured.latency).toBe(200);
    expect(configured.loss).toBe(0.04);
    await summary.click();
    await page.evaluate(() => window.game.key("KeyW", true));
    const pushed = await frames(page, 130);
    await page.evaluate(() => window.game.key("KeyW", false));
    expect(pushed.position[2]).toBeLessThan(start.position[2] - 2);
    expect(pushed.cubes.every((cube) => cube.predicted)).toBe(true);
    expect(pushed.confirmed).toBeGreaterThan(start.confirmed + 90);
    expect(errors).toEqual([]);
});

test("a thrown cube and a remote walker snap back without a render trail under link faults", async ({
    page,
}) => {
    const errors = await open(page, "?edge");
    const initial = await frames(page, 25);
    expect([initial.latency, initial.loss]).toEqual([100, 0.02]);
    await page.evaluate(() => window.game.mouse((Math.atan2(0.15, 4) + Math.PI / 2) * 720, 108, 1));
    expect((await frames(page, 32)).cubes[0]!.seat).toBe(1);
    await page.evaluate(() => window.game.mouse(0, -0.58 * 720, 0));
    await frames(page, 45);
    await page.evaluate(() => window.game.mouse(0, 0, 1));
    let cubeFell = false;
    let walkerFell = false;
    let cubeReturned = false;
    let walkerReturned = false;
    for (let i = 0; i < 185 && !(cubeReturned && walkerReturned); i++) {
        const { edge } = await frames(page);
        const { cube, walker } = edge!;
        cubeFell ||= cube.fixed[0]! > 22.5 && cube.fixed[1]! < 0;
        walkerFell ||= walker.fixed[0]! > 22.5 && walker.fixed[1]! < 0;
        if (cube.returns && !cubeReturned) {
            expect(cubeFell).toBe(true);
            expect(cube.rendered[0]).toBeCloseTo(1.24, 1);
            expect(cube.rendered[2]).toBeCloseTo(12.5, 1);
            cubeReturned = true;
        }
        // Taking the seat put it there once already.
        if (walker.returns > initial.edge!.walker.returns && !walkerReturned) {
            expect(walkerFell).toBe(true);
            expect(walker.rendered[0]).toBeCloseTo(7.65, 1);
            expect(walker.rendered[2]).toBeCloseTo(9.05, 1);
            walkerReturned = true;
        }
    }
    expect(cubeReturned && walkerReturned).toBe(true);
    expect(errors).toEqual([]);
});

test("the in-tab bot grabs and throws a cube that stays inside the edge", async ({ page }) => {
    const errors = await open(page);
    const holding = await frames(page, 140);
    const index = holding.cubes.findIndex((cube) => cube.seat === 2);
    expect(index).toBeGreaterThanOrEqual(0);
    const released = await frames(page, 80);
    expect(released.cubes[index]).toMatchObject({ seat: 0, lastSeat: 2 });
    expect(
        Math.hypot(
            ...released.cubes[index]!.pose.map((v, i) => v - holding.cubes[index]!.pose[i]!),
        ),
    ).toBeGreaterThan(1);
    const settled = await frames(page, 75);
    const [x, y, z] = settled.cubes[index]!.pose;
    expect(x - settled.position[0]!).toBeGreaterThan(4);
    expect(x).toBeGreaterThan(-17.3);
    expect(x).toBeLessThan(22.3);
    expect(z).toBeGreaterThan(-6.8);
    expect(z).toBeLessThan(32.8);
    expect(y).toBeGreaterThan(0.5);
    expect(errors).toEqual([]);
});

test("four pages use their own cameras and share the same Bun server and cubes", async ({
    page,
    context,
}) => {
    const other = await context.newPage();
    const server = `?server=${await serve()}`;
    const errors = await open(page, server);
    const otherErrors = await open(other, server);
    const start = await frames(page, 2),
        remoteStart = await frames(other, 2);
    expect([start.slot, remoteStart.slot].sort()).toEqual([0, 1]);
    await expect(page.getByLabel("Round trip", { exact: true })).toBeDisabled();
    await page.evaluate(() => window.game.key("KeyW", true));
    let own = start,
        remote = remoteStart;
    await expect
        .poll(async () => {
            own = await frames(page, 2);
            remote = await frames(other, 2);
            return Math.abs(remote.remote[2]! - remoteStart.remote[2]!);
        })
        .toBeGreaterThan(3);
    const displaced = (state: State, index: number) =>
        state.cubes[index]!.pose[2]! < start.cubes[index]!.pose[2]! - 0.5;
    let moved = -1;
    await expect
        .poll(async () => {
            own = await frames(page, 2);
            remote = await frames(other, 2);
            moved = own.cubes.findIndex(
                (_, index) => displaced(own, index) && displaced(remote, index),
            );
            return moved;
        })
        .toBeGreaterThanOrEqual(0);
    await page.evaluate(() => window.game.key("KeyW", false));
    expect(remote.position[0]).toBeCloseTo(remoteStart.position[0]!, 2);
    expect(start.cameraSlots).toEqual([start.slot]);
    expect(remoteStart.cameraSlots).toEqual([remoteStart.slot]);
    for (const slot of [2, 3]) {
        const joined = await context.newPage();
        errors.push(...(await open(joined, server)));
        const state = await frames(joined);
        expect(state.slot).toBe(slot);
        expect(state.cameraSlots).toEqual([slot]);
        expect(displaced(state, moved)).toBe(true);
    }
    expect(errors.concat(otherErrors)).toEqual([]);
});

async function checkGrabAndThrow(
    page: Page,
    press: (holding: boolean) => Promise<void>,
    release: (holding: boolean) => Promise<void>,
    aimLevel: () => Promise<void>,
) {
    const aimed = await frames(page);
    const index = aimed.aimedCube;
    expect(index).toBeGreaterThanOrEqual(0);
    expect(aimed.cubes[index]!.lit).toBeGreaterThan(0.2);
    await press(false);
    const grabbed = (await frames(page, 8)).cubes[index]!;
    await release(false);
    expect(grabbed).toMatchObject({ seat: 1, lastSeat: 1 });
    expect(grabbed.color).not.toEqual(aimed.cubes[index]!.color);
    expect(grabbed.lit).toBeGreaterThan(0);
    await frames(page, 25);
    await aimLevel();
    const woundUp = (await frames(page, 20)).cubes[index]!;
    await press(true);
    const thrown = (await frames(page, 8)).cubes[index]!;
    await release(true);
    expect(thrown).toMatchObject({ seat: 0, lastSeat: 1 });
    expect(thrown.color).toEqual(grabbed.color);
    expect(thrown.pose[2]!).toBeLessThan(woundUp.pose[2]! - 0.25);
}

test("mouse aim, grab and throw", async ({ page }) => {
    const errors = await open(page);
    await page.evaluate(() => window.game.mouse(0, 10));
    await checkGrabAndThrow(
        page,
        () => page.evaluate(() => window.game.mouse(0, 0, true)),
        async () => {
            await page.evaluate(() => window.game.mouse(0, 0, false));
            await frames(page);
        },
        () => page.evaluate(() => window.game.mouse(0, -190)),
    );
    expect(errors).toEqual([]);
});

test("the click that captures the mouse only focuses; the next one grabs", async ({ page }) => {
    await open(page);
    const start = await frames(page, 10);
    const index = start.aimedCube;
    expect(index).toBeGreaterThanOrEqual(0);
    expect(start.cubes[index]!.lit).toBe(0);
    await page.locator("canvas").click();
    // The cube lights once the browser grants the lock, a task after the click.
    await expect.poll(async () => (await frames(page, 1)).cubes[index]!.lit).toBeGreaterThan(0.2);
    expect((await frames(page, 8)).cubes[index]!.seat).toBe(0);
    await page.mouse.down();
    expect((await frames(page, 8)).cubes[index]!.seat).toBe(1);
    await page.mouse.up();
});

test("right click sets down and does nothing empty-handed", async ({ page }) => {
    await open(page);
    await page.evaluate(() => window.game.mouse(0, 0, 2));
    expect((await frames(page, 8)).cubes.every((cube) => cube.seat !== 1)).toBe(true);
    await page.evaluate(() => window.game.mouse(0, 0, 0));
    await frames(page);
    await page.evaluate(() => window.game.mouse(0, 0, 1));
    const grabbed = await frames(page, 8);
    const index = grabbed.cubes.findIndex((cube) => cube.seat === 1);
    expect(index).toBeGreaterThanOrEqual(0);
    await page.evaluate(() => window.game.mouse(0, 0, 0));
    const before = (await frames(page, 30)).cubes[index]!;
    await page.evaluate(() => window.game.mouse(0, 0, 2));
    const released = (await frames(page, 8)).cubes[index]!;
    expect(released.seat).toBe(0);
    expect(released.lastSeat).toBe(1);
    expect(Math.abs(released.pose[2]! - before.pose[2]!)).toBeLessThan(0.3);
});

test.describe("phone controls", () => {
    test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });
    test("touch aim, grab and throw at 390×844", async ({ page }) => {
        const errors = await open(page);
        await page.evaluate(() => {
            window.game.touch(10, 280, 400);
            window.game.touch(10, 280, 407);
        });
        await frames(page);
        await page.evaluate(() => window.game.cancel(10));
        const grab = page.locator("[data-touch-action=grab]");
        const toss = page.locator("[data-touch-action=throw]");
        await expect(grab).toHaveText("Grab");
        await expect(toss).toBeHidden();
        await checkGrabAndThrow(
            page,
            async (holding) => {
                if (holding) {
                    await expect(grab).toHaveText("Set down");
                    await expect(toss).toBeVisible();
                }
                await (holding ? toss : grab).dispatchEvent("pointerdown", { pointerId: 11 });
            },
            (holding) => (holding ? toss : grab).dispatchEvent("pointerup", { pointerId: 11 }),
            async () => {
                await page.evaluate(() => {
                    window.game.touch(12, 280, 445);
                    window.game.touch(12, 280, 400);
                });
                await frames(page);
                await page.evaluate(() => window.game.cancel(12));
            },
        );
        await expect(grab).toHaveText("Grab");
        await expect(toss).toBeHidden();
        expect(errors).toEqual([]);
    });
    test("floating stick, look and Grab coexist with the network panel at 390×844", async ({
        page,
    }) => {
        const errors = await open(page);
        const initial = await frames(page, 45);
        await page.evaluate(() => {
            window.game.touch(1, 80, 620);
            window.game.touch(1, 80, 550);
            window.game.touch(2, 280, 450);
            window.game.touch(2, 310, 450);
        });
        const moved = await frames(page, 15);
        expect(moved.position[2]).toBeLessThan(initial.position[2]! - 0.2);
        expect(moved.yaw).not.toBe(initial.yaw);
        await expect(page.locator("[data-touch-stick]")).toBeVisible();
        const grab = page.getByRole("button", { name: "Grab", exact: true });
        await expect(grab).toBeVisible();
        const bounds = await grab.boundingBox(),
            panel = await page.locator("details[aria-label='Network simulator']").boundingBox();
        expect(bounds!.y).toBeGreaterThan(panel!.y + panel!.height);
        expect(panel!.x).toBeGreaterThanOrEqual(0);
        expect(panel!.x + panel!.width).toBeLessThanOrEqual(390);
        await page.evaluate(() => {
            window.game.cancel(1);
            window.game.cancel(2);
        });
        await frames(page);
        await expect(page.locator("[data-touch-stick]")).toBeHidden();
        expect(errors).toEqual([]);
    });
});
