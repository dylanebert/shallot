import { expect, spyOn, test } from "bun:test";
import * as timers from "node:timers/promises";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { ROOMS_LIST_HEADER } from "../extras/multiplayer";
import { serveGame, serveRooms, serveWebSocket } from "../extras/multiplayer/bun";
import type { Game } from "../extras/multiplayer/game";
import { verifyPublishedRooms } from "./publish-verify";

const local = { hostname: "127.0.0.1", port: 0 };
const game: Game = {
    plugins: [],
    schema: [],
    maxClients: 1,
    rules: () => [],
    validateIntent: () => false,
    applyIntent() {},
};
const endpoint = ({ port }: { port: number | undefined }) => `ws://${local.hostname}:${port}`;

test.each(["admit", "refuse", "throw"] as const)(
    "rooms verification distinguishes admission, explicit refusal and hook failure: %s",
    async (outcome) => {
        const credentials: (string | null)[] = [];
        let joins = 0;
        const host = serveRooms(
            {
                ...game,
                onAuth:
                    outcome === "admit"
                        ? undefined
                        : async (credential) => {
                              credentials.push(credential);
                              if (outcome === "throw") throw new Error("Internal failure");
                              return { reason: "Unknown room or invalid intent" };
                          },
                onJoin: () => {
                    joins++;
                },
            },
            local,
        );
        try {
            const verification = verifyPublishedRooms(endpoint(host));
            if (outcome === "throw") await expect(verification).rejects.toThrow("before admission");
            else expect(await verification).toBe(true);
            expect(credentials).toEqual(outcome === "admit" ? [] : [null]);
            expect(joins).toBe(outcome === "admit" ? 1 : 0);
        } finally {
            host.stop();
        }
    },
);

/** Verifies against a host that answers `answer`, or as a rooms host does; its waits are recorded, not waited. */
async function probe(
    answer: (request: Request, asked: number) => Response | undefined,
    { budget, connect }: { budget?: number; connect?: (close: () => void) => void } = {},
) {
    const waits: number[] = [];
    const asked: Record<string, number> = {};
    const host = serveWebSocket({
        ...local,
        fetch(request) {
            asked[request.method] = (asked[request.method] ?? 0) + 1;
            return (
                answer(request, asked[request.method]!) ??
                (request.method === "POST"
                    ? Response.json({ code: "TEST", creator: "test" }, { status: 201 })
                    : Response.json([], { headers: { [ROOMS_LIST_HEADER]: "1" } }))
            );
        },
        connect(connection) {
            if (connect) connect(() => connection.close(1008, "Unknown room or invalid intent"));
            else connection.socket.sendText("room:TEST");
        },
        disconnect() {},
    });
    const sleep = spyOn(timers, "setTimeout").mockImplementation((async (
        delay: number,
        _value: unknown,
        { signal }: { signal: AbortSignal },
    ) => {
        signal.throwIfAborted();
        waits.push(delay);
    }) as unknown as typeof timers.setTimeout);
    try {
        const result = await verifyPublishedRooms(endpoint(host), budget ?? TIMEOUT.startup).catch(
            (error: Error) => error.message,
        );
        return { result, waits, asked };
    } finally {
        sleep.mockRestore();
        host.stop(true);
    }
}

test("a host still starting is asked again, less and less often", async () => {
    const { result, waits, asked } = await probe((request, asked) =>
        request.method === "GET" && asked < 7
            ? new Response(null, { status: asked % 2 ? 503 : 500 })
            : undefined,
    );
    expect(result).toBe(true);
    expect(asked).toEqual({ ["GET"]: 7, ["POST"]: 1 });
    expect(waits).toEqual([250, 500, 1000, 2000, 2000, 2000]);
});

test("a refused connection is asked again", async () => {
    const fetch = spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("refused"));
    try {
        const { result, waits } = await probe(() => undefined);
        expect(result).toBe(true);
        expect(waits).toEqual([250]);
    } finally {
        fetch.mockRestore();
    }
});

test.each([
    ["1", 1000],
    ["0", 250],
    [undefined, 1000],
    ["soon", 1000],
] as const)("a full host is asked again after its Retry-After: %s", async (after, wait) => {
    const { result, waits, asked } = await probe((request, asked) =>
        request.method === "POST" && asked === 1
            ? new Response(null, { status: 503, headers: after ? { "Retry-After": after } : {} })
            : undefined,
    );
    expect(result).toBe(true);
    expect(waits).toEqual([wait]);
    expect(asked.POST).toBe(2);
});

test("a Retry-After date is waited for, and one past the budget is refused at once", async () => {
    const full = (after: string) => (request: Request, asked: number) =>
        request.method === "POST" && asked === 1
            ? new Response(null, { status: 503, headers: { "Retry-After": after } })
            : undefined;
    const dated = await probe(full(new Date(Date.now() + 10_000).toUTCString()));
    expect(dated.result).toBe(true);
    expect(dated.waits[0]).toBeGreaterThan(8000);
    expect(dated.waits[0]).toBeLessThanOrEqual(10_000);
    const late = await probe(full("60"), { budget: 5000 });
    expect(late.result).toContain("Retry-After exceeds the verification budget");
    expect(late.waits).toEqual([]);
});

test.each([
    ["GET", { status: 404 }, undefined, "GET /rooms returned 404, expected 200"],
    ["GET", {}, {}, "GET /rooms did not return a room listing"],
    [
        "GET",
        {},
        [{ code: 1, clients: 1, maxClients: 2 }],
        "GET /rooms did not return a room listing",
    ],
    ["GET", {}, [{ code: "A", clients: 1 }], "GET /rooms did not return a room listing"],
    ["POST", { status: 409 }, undefined, "POST /rooms returned 409, expected 201"],
    ["POST", { status: 201 }, { code: "", creator: "a" }, "did not return a room reservation"],
    ["POST", { status: 201 }, { code: "TEST" }, "did not return a room reservation"],
] as const)("a rooms host that answers %s with %j %j fails", async (method, init, body, error) => {
    const { result } = await probe((request) =>
        request.method === method
            ? Response.json(body ?? null, { headers: { [ROOMS_LIST_HEADER]: "1" }, ...init })
            : undefined,
    );
    expect(result).toContain(error);
});

test("a room that closes, or says nothing, before admission fails", async () => {
    expect((await probe(() => undefined, { connect: (close) => close() })).result).toContain(
        "before admission (code 1008)",
    );
    expect((await probe(() => undefined, { connect() {}, budget: 60 })).result).toContain(
        "Server verification failed",
    );
});

test("a single-room host keeps page verification, but an unreachable host cannot verify", async () => {
    const host = await serveGame(game, { ...local, fetch: () => Response.json([]) });
    const url = endpoint(host);
    try {
        expect(await verifyPublishedRooms(url)).toBe(false);
    } finally {
        host.stop();
    }
    await expect(verifyPublishedRooms(url, 50)).rejects.toThrow("Server verification failed");
});

test("an unknown rooms header version leaves verification to the page", async () => {
    let requests = 0;
    const host = await serveGame(game, {
        ...local,
        fetch() {
            requests++;
            return Response.json([], { headers: { [ROOMS_LIST_HEADER]: "2" } });
        },
    });
    try {
        expect(await verifyPublishedRooms(endpoint(host))).toBe(false);
        expect(requests).toBe(1);
    } finally {
        host.stop();
    }
});
