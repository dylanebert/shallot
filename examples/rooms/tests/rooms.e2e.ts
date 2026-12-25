import { execFileSync, spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { holdFrames, pipelineWarnings } from "@dylanebert/shallot/testing";
import { expect, type Locator, type Page, test } from "playwright/test";
import { type PreviewServer, preview } from "vite";

test.use(pipelineWarnings);
// A software adapter's frame costs by the pixel, so only a subject whose claim is a layout sets a larger size.
test.use({ viewport: { width: 320, height: 180 } });

const players = (page: Page) => page.locator("#players li");
const action = (page: Page, name: string) => page.getByRole("button", { name, exact: true });
const plus = (page: Page, seat: number) => action(page, `Open actions for seat ${seat}`);
const box = async (locator: Locator) => (await locator.boundingBox())!;
const seatBoxes = async (page: Page) => Promise.all((await players(page).all()).map(box));
const noFocus = async (page: Page) => expect(page.locator(".ec :focus")).toHaveCount(0);

async function expectSeatPopup(page: Page, slot: number) {
    const seat = await box(plus(page, slot));
    const group = page.getByRole("group", { name: `Seat ${slot} actions` });
    const popup = await box(group);
    const { width, height } = page.viewportSize()!;
    expect(popup.x).toBe(seat.x);
    expect(popup.width).toBe(seat.width);
    const bottom = seat.y + seat.height;
    expect(popup.y).toBe(bottom + popup.height <= height ? bottom : seat.y - popup.height);
    expect(popup.x).toBeGreaterThanOrEqual(0);
    expect(popup.y).toBeGreaterThanOrEqual(0);
    expect(popup.x + popup.width).toBeLessThanOrEqual(width);
    expect(popup.y + popup.height).toBeLessThanOrEqual(height);
    await expect(group).toHaveCSS("border-left-color", "rgb(212, 149, 96)");
    await expect(plus(page, slot)).toHaveCSS("border-top-color", "rgb(212, 149, 96)");
    return popup;
}
const raised = "rgb(60, 50, 44)";
const line = "rgb(42, 36, 32)";
const muted = "rgb(160, 140, 120)";

async function expectRaisedRow(page: Page, row: Locator, phone: boolean) {
    await page.mouse.move(0, 0);
    const bounds = await box(row);
    await expect(row).toHaveCSS("background-color", raised);
    if (!phone) {
        await row.hover();
        await expect(row).toHaveCSS("border-top", `1px solid ${muted}`);
        expect(await box(row)).toEqual(bounds);
        await page.mouse.down();
        await expect(row).toHaveCSS("background-color", line);
        expect(await box(row)).toEqual(bounds);
        // Release beside the row without clicking it or dismissing its menu.
        await page.mouse.move(bounds.x - 1, bounds.y + bounds.height / 2);
        await page.mouse.up();
    }
}

async function capture(page: Page, name: string) {
    const directory = process.env.SHALLOT_CONTROLS_CAPTURE_DIR;
    if (!directory) return;
    await page.evaluate(() => document.fonts.ready);
    await page.mouse.move(0, 0);
    await page.screenshot({ path: `${directory}/${name}.png`, scale: "css" });
}

async function expectCopyFeedback(page: Page, button: Locator) {
    await expect(button).toHaveAccessibleName("Room code copied");
    await expect(button.locator("svg")).toHaveAttribute("data-icon", "check");
    await expect(page.locator("#status")).toBeHidden();
    const announcement = page.getByText("Room code copied", { exact: true });
    await expect(announcement).toHaveCount(1);
    await expect(announcement).toHaveAttribute("role", "status");
    await expect(announcement).toHaveCSS("clip-path", "inset(50%)");
    await page.clock.runFor(1501);
    await expect(button.locator("svg")).toHaveAttribute("data-icon", "copy");
    await expect(announcement).toHaveCount(0);
    await page.clock.resume();
}

async function expectProfilerToggle(page: Page, advance: () => Promise<void>) {
    const profiler = page.locator("[data-shallot-profile]");
    await expect(profiler).toBeHidden();
    await page.keyboard.press("F3");
    await expect
        .poll(async () => {
            await advance();
            return profiler.isVisible();
        })
        .toBe(true);
    await page.keyboard.press("F3");
    await expect
        .poll(async () => {
            await advance();
            return profiler.isVisible();
        })
        .toBe(false);
}

async function expectEntryRoute(page: Page) {
    const { width, height } = page.viewportSize()!;
    await expect
        .poll(async () => {
            const png = await page.screenshot({
                clip: { x: width / 2, y: height / 2, width: 16, height: height / 2 },
            });
            return page.evaluate(
                async (bytes) => {
                    const bitmap = await createImageBitmap(
                        new Blob([Uint8Array.from(bytes)], { type: "image/png" }),
                    );
                    const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext(
                        "2d",
                    )!;
                    context.drawImage(bitmap, 0, 0);
                    const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
                    const colors = new Set<number>();
                    for (let i = 0; i < data.length; i += 4)
                        colors.add((data[i]! << 16) | (data[i + 1]! << 8) | data[i + 2]!);
                    return colors.size;
                },
                [...png],
            );
        })
        .toBeGreaterThan(2);
}

type Bounds = { left: number; right: number; bottom: number; width: number; height: number };

async function botBounds(page: Page): Promise<Bounds> {
    const png = await page.screenshot({ scale: "css" });
    return page.evaluate(
        async (bytes) => {
            const bitmap = await createImageBitmap(
                new Blob([Uint8Array.from(bytes)], { type: "image/png" }),
            );
            const { width, height } = bitmap;
            const context = new OffscreenCanvas(width, height).getContext("2d")!;
            context.drawImage(bitmap, 0, 0);
            const { data } = context.getImageData(0, 0, width, height);
            let left = width,
                right = -1,
                bottom = -1;
            for (let y = 0; y < height; y++)
                for (let x = 0; x < width; x++) {
                    const i = 4 * (y * width + x);
                    const r = data[i]!,
                        g = data[i + 1]!,
                        b = data[i + 2]!;
                    if (g > r + 20 && b > r + 20) {
                        left = Math.min(left, x);
                        right = Math.max(right, x);
                        bottom = y;
                    }
                }
            return { left, right, bottom, width, height };
        },
        [...png],
    );
}

/** A thin bot walks from its spawn and leaves a phone view within a few held frames, so this runs one frame
 * per read and returns the bounds of the first frame that draws the bot once the roster names it. */
async function firstBotBounds(page: Page, frames: { run(count?: number): Promise<void> }) {
    let bounds: Bounds | undefined;
    await expect
        .poll(async () => {
            await frames.run();
            const roster = await players(page).allInnerTexts();
            if (roster[1] !== "Bot 1") return [roster, false];
            bounds = await botBounds(page);
            return [roster, bounds.right >= bounds.left];
        })
        .toEqual([["You", "Bot 1", "", ""], true]);
    return bounds!;
}

function expectBotClear(bounds: Bounds) {
    expect(bounds.right - bounds.left).toBeGreaterThan(16);
    expect(bounds.left).toBeGreaterThanOrEqual(16);
    expect(bounds.right).toBeLessThan(bounds.width - 16);
    // The start of the floor hint is below this line at both authored viewports.
    expect(bounds.bottom).toBeLessThan(bounds.height * 0.71);
}

const root = fileURLToPath(new URL("..", import.meta.url));

async function server(bundleDir?: string) {
    const child = spawn("bun", bundleDir ? ["server.js"] : ["server.ts", "--port", "0"], {
        cwd: bundleDir ?? root,
        env: { ...process.env, PORT: bundleDir ? "0" : undefined },
        stdio: ["ignore", "pipe", "inherit"],
    });
    const exit = new Promise<void>((resolve) => {
        child.once("close", () => resolve());
    });
    const stop = async () => {
        child.kill();
        await exit;
    };
    try {
        const port = await new Promise<string>((resolve, reject) => {
            let output = "";
            child.stdout.setEncoding("utf8");
            child.stdout.on("data", (chunk: string) => {
                output += chunk;
                const port = /Rooms server listening on port (\d+)/.exec(output)?.[1];
                if (port) resolve(port);
            });
            child.once("error", reject);
            child.once("exit", (code) => reject(new Error(`Bun server exited: ${code}`)));
        });
        return {
            address: `http://127.0.0.1:${port}/`,
            query: `/?server=ws://127.0.0.1:${port}`,
            stop,
        };
    } catch (error) {
        await stop();
        throw error;
    }
}

async function touchTargets(page: Page) {
    for (const target of await page.locator(".ec :is(button, input):visible").all()) {
        const { x, y, width, height } = await box(target);
        expect(width).toBeGreaterThanOrEqual(44);
        expect(height).toBeGreaterThanOrEqual(44);
        expect(x).toBeGreaterThanOrEqual(16);
        expect(y).toBeGreaterThanOrEqual(16);
        expect(x + width).toBeLessThanOrEqual(390 - 16);
        expect(y + height).toBeLessThanOrEqual(844 - 16);
    }
}

for (const phone of [false, true]) {
    const size = phone ? "phone" : "desktop";
    test.describe(size, () => {
        test.use({
            viewport: phone ? { width: 390, height: 844 } : { width: 1280, height: 800 },
            hasTouch: phone,
            isMobile: phone,
        });
        const use = (target: Locator) => (phone ? target.tap() : target.click());

        test("entry offers direct code entry; local party fills fixed seats", async ({ page }) => {
            const frames = await holdFrames(page, "#players .member");
            await page.goto("/");
            const lobby = page.getByRole("region", { name: "Join a room" });
            const input = page.getByRole("textbox", { name: "Room code" });
            const quick = action(page, "Quick join");
            const create = action(page, "Create private room");
            await expect(lobby.getByRole("button")).toHaveText([
                "Quick join",
                "Create private room",
                "Join",
            ]);
            await expect(lobby.locator("[aria-expanded]")).toHaveCount(0);
            await expect(input).toBeVisible();
            await expect(create.locator("svg")).toHaveAttribute("data-icon", "lock");
            await expect(create).toHaveAccessibleDescription("Only people with the code can join");
            for (const side of ["left", "right"])
                expect(
                    await input.evaluate(
                        (el, side) =>
                            parseFloat(getComputedStyle(el).getPropertyValue(`padding-${side}`)),
                        side,
                    ),
                ).toBeGreaterThanOrEqual(8);
            await expect(action(page, "Jump")).toBeHidden();
            await expectEntryRoute(page);
            if (!phone) await expectProfilerToggle(page, frames.run);
            await expect(create).toHaveAttribute("title", "Only people with the code can join");
            await expectRaisedRow(page, create, phone);
            await noFocus(page);
            await page.keyboard.press("Tab");
            await noFocus(page);
            if (phone) await touchTargets(page);
            await capture(page, `entry-${size}`);

            await use(quick);
            await expect(players(page)).toHaveText(["You", "", "", ""]);
            await expect(page.getByRole("img", { name: "Human player" })).toHaveAttribute(
                "data-icon",
                "user",
            );
            await expect(page.getByRole("img", { name: "Party leader" })).toHaveAttribute(
                "data-icon",
                "star",
            );
            await expect(page.locator("#status")).toBeHidden();
            await expect(action(page, "Copy room code")).toBeHidden();
            if (!phone) await expectProfilerToggle(page, frames.run);
            await noFocus(page);
            const before = await seatBoxes(page);
            const [first] = before;
            expect(first!.x).toBe(phone ? 16 : 24);
            for (const [index, rect] of before.entries()) {
                expect([rect.x, rect.width, rect.height]).toEqual([
                    first!.x,
                    first!.width,
                    first!.height,
                ]);
                expect(rect.y).toBe(first!.y + index * (first!.height + 8));
            }
            await expect(players(page).first().locator(".member")).toHaveCSS(
                "background-color",
                raised,
            );
            for (const seat of [2, 3, 4]) {
                await expect(plus(page, seat)).toHaveCSS("background-color", line);
                expect(await box(plus(page, seat))).toEqual(before[seat - 1]);
                await expect(
                    players(page)
                        .nth(seat - 1)
                        .getByRole("button"),
                ).toHaveCount(1);
                await expect(plus(page, seat).locator("svg[data-icon='plus']")).toHaveCount(1);
                await expect(plus(page, seat)).toHaveAttribute(
                    "title",
                    `Open actions for seat ${seat}`,
                );
            }
            const leave = action(page, "Leave");
            await expect(leave.locator("svg[data-icon='leave']")).toHaveCount(1);
            await expect(leave).toHaveAttribute("title", "Leave");
            if (!phone) {
                await leave.hover();
                await expect(leave).toHaveCSS("cursor", "pointer");
                await expect(leave).toHaveCSS("border-top-color", muted);
            }
            const right = await box(page.locator("#room-actions"));
            expect(right.x).toBeGreaterThan(first!.x + first!.width);
            expect(right.x + right.width).toBe(phone ? 390 - 16 : 1280 - 24);

            await use(plus(page, 2));
            await expectSeatPopup(page, 2);
            await use(action(page, "Add bot"));
            expectBotClear(await firstBotBounds(page, frames));
            await use(plus(page, 2));
            await use(action(page, "Remove bot"));
            await expect
                .poll(async () => {
                    await frames.run(4);
                    return players(page).allInnerTexts();
                })
                .toEqual(["You", "", "", ""]);
            await use(plus(page, 3));
            await expectSeatPopup(page, 3);
            await noFocus(page);
            await expect(plus(page, 3)).toHaveAttribute("aria-expanded", "true");
            const add = action(page, "Add bot");
            await expect(
                players(page).nth(2).getByRole("button", { name: "Add bot" }),
            ).toBeVisible();
            await expect(action(page, "Copy code")).toBeHidden();
            expect(await seatBoxes(page)).toEqual(before);
            await use(add);
            await expect
                .poll(async () => {
                    await frames.run(4);
                    return players(page).allInnerTexts();
                })
                .toEqual(["You", "", "Bot 1", ""]);
            await expect(players(page).nth(2).getByRole("img", { name: "Bot" })).toHaveAttribute(
                "data-icon",
                "bot",
            );
            await expect(action(page, "Remove bot")).toBeHidden();
            await expect(page.getByRole("img", { name: "Party leader" })).toHaveCount(1);
            expect(await seatBoxes(page)).toEqual(before);
            await noFocus(page);

            await use(plus(page, 4));
            const menu = page.getByRole("group", { name: "Seat 4 actions" });
            const popup = await expectSeatPopup(page, 4);
            await frames.run(2);
            expectBotClear(await botBounds(page));
            await capture(page, `in-tab-${size}`);
            if (phone) {
                await expect(action(page, "Jump")).toBeVisible();
                const name = players(page).nth(2).locator(".member span");
                await name.evaluate((el) => {
                    el.textContent = "A very long player name ".repeat(8);
                });
                expect(await name.evaluate((el) => el.scrollWidth > el.clientWidth)).toBe(true);
                expect(await seatBoxes(page)).toEqual(before);
                expect(await box(menu)).toEqual(popup);
                expect(await box(page.locator("#room-actions"))).toEqual(right);
                await touchTargets(page);
            }
            const viewport = page.viewportSize()!;
            await page.setViewportSize({ ...viewport, height: popup.y + popup.height - 1 });
            await expect(menu).toHaveClass(/above/);
            await expectSeatPopup(page, 4);
            await page.setViewportSize(viewport);
            await page.keyboard.press("Escape");
            await expect(add).toBeHidden();
            await expect(plus(page, 4)).toHaveAttribute("aria-expanded", "false");
            await use(plus(page, 4));
            await use(players(page).first().locator(".member"));
            await expect(add).toBeHidden();
            await use(plus(page, 3));
            await expectSeatPopup(page, 3);
            await expect(action(page, "Remove bot")).toBeVisible();
            await use(action(page, "Remove bot"));
            await expect(players(page)).toHaveText(["You", "", "", ""]);
            expect(await seatBoxes(page)).toEqual(before);
            await noFocus(page);
            await page.evaluate(() => {
                window.addEventListener(
                    "keydown",
                    (event) => {
                        if (
                            event.code === "KeyW" &&
                            !event.defaultPrevented &&
                            event.target === document.body
                        )
                            document.body.dataset.gameKey = event.code;
                    },
                    { once: true },
                );
            });
            await page.keyboard.press("KeyW");
            await expect(page.locator("body")).toHaveAttribute("data-game-key", "KeyW");

            await use(action(page, "Drop connection"));
            await expect(page.getByText(/Connection dropped/)).toBeVisible();
            await expect(players(page)).toHaveText(["You", "", "", ""]);
            await expect(plus(page, 1)).toHaveCount(0);
            await expect(plus(page, 2)).toBeDisabled();
            await expect(plus(page, 2)).toHaveCSS("background-color", "rgb(28, 25, 23)");
            await expect(plus(page, 2)).toHaveCSS("color", muted);
            const resume = action(page, "Resume connection");
            await expect(resume).toHaveAttribute("aria-pressed", "true");
            await use(resume);
            // One frame per read: the notice clears 2.5 s after the frame that shows it.
            await expect
                .poll(async () => {
                    await frames.run();
                    return page.locator("#status").textContent();
                })
                .toBe("Rejoined as the same player.");
            await expect(plus(page, 2)).toBeEnabled();
            await noFocus(page);
            await use(leave);
            await expect
                .poll(async () => {
                    await frames.run(3);
                    return action(page, "Quick join").isVisible();
                })
                .toBe(true);
            await frames.run(3);
            await expectEntryRoute(page);
            await noFocus(page);
        });

        test("two server pages share a bot; only the leader can manage it", async ({
            page,
            context,
        }) => {
            const host = await server();
            try {
                await context.grantPermissions(["clipboard-read", "clipboard-write"]);
                // Install for both tabs before holdFrames wraps requestAnimationFrame.
                await page.clock.install();
                const twoMembers = "#players li:nth-child(2) .member";
                const leaderFrames = await holdFrames(page, twoMembers);
                await page.goto(host.address);
                await use(action(page, "Create private room"));
                await expect(players(page)).toHaveText(["You", "", "", ""]);
                const codeButton = action(page, "Copy room code");
                await expect(codeButton).toHaveText(/^[A-Z0-9]{10}$/);
                await expect(codeButton).toHaveAttribute("title", "Copy room code");
                const code = await codeButton.innerText();
                await expect(codeButton).toHaveAccessibleDescription(code);
                await page.clock.pauseAt((await page.evaluate(() => Date.now())) + 1000);
                await use(codeButton);
                expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(code);
                await expectCopyFeedback(page, page.locator("#copy"));
                await noFocus(page);
                await use(plus(page, 2));
                await expectSeatPopup(page, 2);
                if (phone) await touchTargets(page);
                await use(action(page, "Add bot"));
                await expect(players(page)).toHaveText(["You", "Bot 2", "", ""]);
                await leaderFrames.run(3);
                await use(plus(page, 3));
                await expectSeatPopup(page, 3);
                const rows = page.locator("#seat-3-actions button");
                await expect(rows).toHaveText(["Add bot", "Copy code"]);
                for (const row of await rows.all()) await expectRaisedRow(page, row, phone);
                await capture(page, `server-${size}`);
                await page.keyboard.press("Escape");
                await use(plus(page, 2));
                await expectSeatPopup(page, 2);
                if (phone) await touchTargets(page);
                await capture(page, `server-remove-bot-${size}`);
                await use(action(page, "Remove bot"));
                await expect
                    .poll(async () => {
                        await leaderFrames.run(2);
                        return players(page).allInnerTexts();
                    })
                    .toEqual(["You", "", "", ""]);
                const friend = await context.newPage();
                const friendFrames = await holdFrames(friend, twoMembers);
                await friend.goto(host.address);
                await friend.getByRole("textbox", { name: "Room code" }).fill(code);
                await use(action(friend, "Join"));
                await expect(players(friend)).toHaveText(["Player 1", "You", "", ""]);
                await expect
                    .poll(async () => {
                        await leaderFrames.run(2);
                        return players(page).allInnerTexts();
                    })
                    .toEqual(["You", "Player 2", "", ""]);
                await noFocus(friend);
                await expect(friend.getByRole("img", { name: "Human player" })).toHaveCount(2);
                for (const tab of [page, friend]) {
                    const star = tab.getByRole("img", { name: "Party leader" });
                    await expect(star).toHaveCount(1);
                    await expect(
                        players(tab).first().getByRole("img", { name: "Party leader" }),
                    ).toBeVisible();
                }
                await expect(action(friend, "Drop connection")).toBeHidden();
                await use(plus(friend, 4));
                const fallback = action(friend, "Copy code");
                await expectSeatPopup(friend, 4);
                await expect(action(friend, "Add bot")).toBeHidden();
                await expect(
                    friend.getByText(code, { exact: true }).filter({ visible: true }),
                ).toHaveCount(1);
                expect(await friend.locator("#session").innerText()).toMatch(
                    new RegExp(`^Player 1\\s+You\\s+Copy code\\s+${code}$`),
                );
                const [seat, actions] = await Promise.all([
                    box(players(friend).first()),
                    box(friend.locator("#room-actions")),
                ]);
                expect(actions.x).toBeGreaterThan(seat.x + seat.width);
                if (phone) await touchTargets(friend);
                await friend.evaluate(() => navigator.clipboard.writeText(""));
                await friend.clock.pauseAt((await friend.evaluate(() => Date.now())) + 1000);
                await use(fallback);
                expect(await friend.evaluate(() => navigator.clipboard.readText())).toBe(code);
                await expect(fallback).toBeHidden();
                await expectCopyFeedback(friend, friend.locator("#copy"));
                await expect(players(friend)).toHaveText(["Player 1", "You", "", ""]);
                await noFocus(friend);
                await use(plus(page, 4));
                await use(action(page, "Add bot"));
                await expect
                    .poll(async () => {
                        await leaderFrames.run(2);
                        return players(page).allInnerTexts();
                    })
                    .toEqual(["You", "Player 2", "", "Bot 4"]);
                await expect
                    .poll(async () => {
                        await friendFrames.run(2);
                        return players(friend).allInnerTexts();
                    })
                    .toEqual(["Player 1", "You", "", "Bot 4"]);
                await expect(action(friend, "Add bot")).toHaveCount(0);
                await expect(plus(friend, 4)).toHaveCount(0);
                await capture(friend, `server-observer-${size}`);
                await use(action(page, "Leave"));
                await friend.keyboard.press("Escape");
                await expect
                    .poll(async () => {
                        await friendFrames.run(4);
                        return players(friend).allInnerTexts();
                    })
                    .toEqual(["", "You", "", "Bot 4"]);
                await expect(friend.getByRole("img", { name: "Party leader" })).toHaveCount(1);
                await expect(
                    players(friend).nth(1).getByRole("img", { name: "Party leader" }),
                ).toBeVisible();
                await use(plus(friend, 4));
                await expectSeatPopup(friend, 4);
                await use(action(friend, "Remove bot"));
                await expect
                    .poll(async () => {
                        await friendFrames.run(2);
                        return players(friend).allInnerTexts();
                    })
                    .toEqual(["", "You", "", ""]);
                for (const slot of [1, 4]) {
                    await use(plus(friend, slot));
                    await expectSeatPopup(friend, slot);
                    if (phone) await touchTargets(friend);
                    await capture(friend, `server-seat-${slot}-${size}`);
                    await friend.keyboard.press("Escape");
                }
            } finally {
                await host.stop();
            }
        });
    });
}

test("a published page can quick join, create and join by code across origins", async ({
    page,
    context,
}) => {
    const directory = await mkdtemp(join(tmpdir(), "shallot-rooms-publish-"));
    let host: Awaited<ReturnType<typeof server>> | undefined;
    let site: PreviewServer | undefined;
    try {
        execFileSync(
            "bun",
            ["build", "server.ts", "--target", "bun", "--outfile", join(directory, "server.js")],
            { cwd: root },
        );
        host = await server(directory);
        const outDir = join(directory, "site");
        execFileSync("bun", ["x", "vite", "build", "--outDir", outDir], {
            cwd: root,
            env: { ...process.env, VITE_SHALLOT_SERVER: host.address.replace(/^http:/, "ws:") },
        });
        site = await preview({ root, build: { outDir }, preview: { host: "127.0.0.1", port: 0 } });
        const address = site.resolvedUrls!.local[0]!;
        expect(new URL(address).origin).not.toBe(new URL(host.address).origin);
        const twoMembers = "#players li:nth-child(2) .member";
        await holdFrames(page, twoMembers);
        await page.goto(address);
        await action(page, "Quick join").click();
        await expect(action(page, "Copy room code")).toHaveText(/^[A-Z0-9]{10}$/);
        await action(page, "Leave").click();
        await action(page, "Create private room").click();
        const codeButton = action(page, "Copy room code");
        await expect(codeButton).toHaveText(/^[A-Z0-9]{10}$/);
        const code = await codeButton.innerText();
        const friend = await context.newPage();
        await holdFrames(friend, twoMembers);
        await friend.goto(address);
        await friend.getByRole("textbox", { name: "Room code" }).fill(code);
        await action(friend, "Join").click();
        await expect(players(friend)).toHaveText(["Player 1", "You", "", ""]);
        await expect(players(page)).toHaveText(["You", "Player 2", "", ""]);
    } finally {
        await Promise.all([site?.close(), host?.stop()]);
        await rm(directory, { recursive: true, force: true, maxRetries: 5 });
    }
});

test("a dropped server seat stays occupied for its peer and resumes", async ({ page, context }) => {
    const host = await server();
    try {
        // The routed socket relays through this process, which a free-running leader starved on Windows.
        const frames = await holdFrames(page, "#players .member");
        const observer = await context.newPage();
        const observerFrames = await holdFrames(observer, "#players li:nth-child(2) .member");
        let drop: (() => Promise<void>) | undefined;
        let reconnect: (() => void) | undefined;
        await page.routeWebSocket("**/*", (route) => {
            if (!drop) {
                const server = route.connectToServer();
                drop = async () => {
                    await server.close();
                    await route.close();
                };
            } else
                reconnect = () => {
                    route.connectToServer();
                };
        });
        await page.goto(host.query);
        await action(page, "Quick join").click();
        const codeButton = action(page, "Copy room code");
        await expect
            .poll(async () => {
                await frames.run();
                return [await players(page).allInnerTexts(), await codeButton.allInnerTexts()];
            })
            .toEqual([["You", "", "", ""], [expect.stringMatching(/^[A-Z0-9]{10}$/)]]);
        const code = await codeButton.innerText();
        await observer.goto(host.address);
        await action(observer, "Quick join").click();
        await expect(players(observer)).toHaveText(["Player 1", "You", "", ""]);
        await expect
            .poll(async () => {
                await frames.run(2);
                return players(page).allInnerTexts();
            })
            .toEqual(["You", "Player 2", "", ""]);
        const before = await seatBoxes(observer);
        await drop!();
        await expect.poll(() => reconnect !== undefined).toBe(true);
        await observerFrames.run(8);
        await expect(players(observer)).toHaveText(["Player 1", "You", "", ""]);
        await expect(plus(observer, 1)).toHaveCount(0);
        expect(await seatBoxes(observer)).toEqual(before);
        reconnect!();
        // One frame per read: the notice clears 2.5 s after the frame that shows it.
        await expect
            .poll(async () => {
                await frames.run();
                return page.locator("#status").textContent();
            })
            .toBe("Rejoined as the same player.");
        await expect(players(page)).toHaveText(["You", "Player 2", "", ""]);
        await expect(codeButton).toHaveText(code);
    } finally {
        await host.stop();
    }
});
