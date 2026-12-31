import { expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import {
    appendFileSync,
    existsSync,
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as readline from "node:readline/promises";
import type { Browser } from "playwright";
import { seededRandom } from "../extras/multiplayer/link";
import * as build from "../project";
import recorded from "./fixtures/publish-fly.json";
import { publishProject } from "./publish";
import * as cloudflare from "./publish-cloudflare";
import * as fly from "./publish-fly";
import * as verify from "./publish-verify";

const ACCOUNTS = ["a", "b"].map((letter) => ({ id: letter.repeat(32), name: `team ${letter}` }));
/** A volume someone adds by hand. */
const ADDED = "vol_2n0l9vl2l9pr635f";

interface FlyApp {
    /** Created by this project's publish, not by someone else. */
    ours: boolean;
    machines: (typeof recorded.machine)[];
    volumes: Record<string, unknown>[];
    ips: { ["Type"]: string }[];
}

interface Manifest {
    name: string;
    kept: number;
    shallot: {
        other: number;
        publish?: { target: string; name: string; accountId: string; server?: fly.FlyLink };
        publishServer?: fly.FlyLink;
    };
}

/**
 * One project published again and again while its two providers persist between runs. A run can fail at
 * any call it makes, a Fly deploy also partway, and others change the accounts between runs.
 */
async function play(seed: number, ran: Record<string, number>): Promise<void> {
    const random = seededRandom(seed);
    const chance = (p: number) => random() < p;
    const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;
    const count = (name: string) => {
        ran[name] = (ran[name] ?? 0) + 1;
    };
    const project = mkdtempSync(join(tmpdir(), "shallot-orders-"));
    const path = join(project, "package.json");
    const manifest = () => JSON.parse(readFileSync(path, "utf8")) as Manifest;
    const written: Manifest = { name: "game", kept: 7, shallot: { other: 42 } };
    writeFileSync(path, JSON.stringify(written));
    writeFileSync(join(project, "server.ts"), "");

    let release = 0;
    const cloud = {
        login: chance(0.8),
        accounts: ACCOUNTS.slice(0, 1),
        workers: new Set<string>(),
    };
    const flight = {
        login: chance(0.8),
        orgs: { personal: "Personal" } as Record<string, string>,
        apps: new Map<string, FlyApp>(),
    };

    // The run in progress.
    let calls: string[] = [];
    /** The call the run fails at, by its place or its name. */
    let failAt: number | string | undefined;
    let interactive = false;
    let before = manifest();
    let expected = manifest();
    let work: string | undefined;
    /** Counts a call; true when this one is the run's fault. */
    const fails = (call: string): boolean => {
        expect(readdirSync(project).includes(".shallot-fly-publish.lock"), call).toBe(
            calls[0] === "server",
        );
        calls.push(call);
        return calls.length === failAt || call === failAt;
    };
    const said = { status: 0, stdout: "", stderr: "" };
    const refused = { status: 1, stdout: "", stderr: "recorded failure" };

    function wrangler(args: string[], env: NodeJS.ProcessEnv) {
        const config = JSON.parse(readFileSync(args[args.indexOf("--config") + 1]!, "utf8"));
        work = join(args[args.indexOf("--config") + 1]!, "..");
        const failed = fails(`wrangler ${args[0]}`);
        const record = (entry: object) =>
            appendFileSync(env.WRANGLER_OUTPUT_FILE_PATH!, `${JSON.stringify(entry)}\n`);
        if (failed) {
            record({ type: "command-failed", code: 9109 });
            return refused;
        }
        if (args[0] === "whoami")
            return {
                ...said,
                status: cloud.login ? 0 : 1,
                stdout: JSON.stringify({
                    loggedIn: cloud.login,
                    accounts: cloud.login ? cloud.accounts : undefined,
                }),
            };
        if (args[0] === "login") {
            expect(interactive).toBe(true);
            cloud.login = true;
            return said;
        }
        const worker = `${config.account_id}/${config.name}`;
        if (args[0] === "versions") {
            if (cloud.workers.has(worker)) return { ...said, stdout: "[]" };
            record({ type: "command-failed", code: 10007 });
            return refused;
        }
        expect(args[0]).toBe("deploy");
        // An existing Worker is updated only through the link the run began with.
        const { publish } = before.shallot;
        if (publish) expect(worker).toBe(`${publish.accountId}/${publish.name}`);
        else expect([...cloud.workers]).not.toContain(worker);
        cloud.workers.add(worker);
        record({
            type: "deploy",
            ["version_id"]: "12345678-rest",
            targets: [`https://${config.name}.team.workers.dev`],
        });
        const server = flying();
        expected.shallot.publish = {
            target: "cloudflare",
            name: config.name,
            accountId: config.account_id,
            ...(server && { server }),
        };
        if (server?.app === expected.shallot.publishServer?.app)
            delete expected.shallot.publishServer;
        count(publish ? "Worker updated" : "Worker created");
        return said;
    }
    /** The server this run publishes. */
    let deploying: string | undefined;
    const flying = () => (deploying ? { target: "fly" as const, app: deploying } : undefined);

    function flyctl(args: string[], cwd: string) {
        const [noun, verb] = args;
        const failed = fails(`fly ${noun} ${verb}`);
        const name = noun === "apps" ? args[2]! : args[args.indexOf("--app") + 1]!;
        const app = flight.apps.get(name);
        const rows = (list: unknown[] = []) => ({
            ...said,
            stdout: JSON.stringify(list.length ? list : null),
        });
        if (failed && noun !== "deploy") return refused;
        if (noun === "auth") {
            if (verb === "login") {
                expect(interactive).toBe(true);
                flight.login = true;
            }
            return flight.login ? said : refused;
        }
        expect(flight.login).toBe(true);
        if (noun === "apps" && verb === "list")
            return { ...said, stdout: JSON.stringify([...flight.apps.keys()].map(appRow)) };
        if (noun === "orgs") return { ...said, stdout: JSON.stringify(flight.orgs) };
        if (noun === "machine" && verb === "list") return rows(app?.machines);
        if (noun === "volumes" && verb === "list") return rows(app?.volumes);
        if (noun === "ips" && verb === "list") return rows(app?.ips);
        if (noun === "apps" && verb === "create") {
            expect(app).toBeUndefined();
            expect(name).toMatch(/^[a-z]+$/);
            expect(Object.keys(flight.orgs)).toContain(args[args.indexOf("--org") + 1]!);
            flight.apps.set(name, { ours: true, machines: [], volumes: [], ips: [] });
            expected.shallot.publishServer = { target: "fly", app: name };
            count("app created");
            return said;
        }
        // Everything below changes an app, which must be this project's.
        const link = before.shallot.publishServer ?? before.shallot.publish?.server;
        expect(app!.ours || link?.app === name).toBe(true);
        if (noun === "ips") {
            expect(args).toContain("--shared");
            app!.ips.push({ ["Type"]: "shared_v4" });
            expect(app!.ips).toHaveLength(1);
            return said;
        }
        expect(noun).toBe("deploy");
        const reach = failed ? pick([0, 1, 2]) : 3;
        if (reach > 0 && !app!.volumes.length)
            app!.volumes.push({ ...recorded.volume, ["attached_machine_id"]: null });
        if (reach > 1) {
            const { vm } = Bun.TOML.parse(readFileSync(join(cwd, "fly.toml"), "utf8")) as {
                vm?: { size: string; memory: string }[];
            };
            const tag = `deployment-01M${String(release++).padStart(23, "0")}`;
            const guest = vm
                ? {
                      ["cpu_kind"]: "shared",
                      cpus: Number(/\d+/.exec(vm[0]!.size)![0]),
                      ["memory_mb"]: Number.parseInt(vm[0]!.memory),
                  }
                : app!.machines[0]!.config.guest;
            const image = `registry.fly.io/${name}:${tag}`;
            app!.machines = [
                {
                    ...recorded.machine,
                    ["image_ref"]: { ...recorded.machine.image_ref, repository: name, tag },
                    config: { ...recorded.machine.config, guest, image },
                },
            ];
            app!.volumes[0]!.attached_machine_id = recorded.machine.id;
            if (failed) return refused;
            deploying = name;
            count(link ? "server updated" : "server created");
            return { ...said, stderr: `image: ${image}\n` };
        }
        count("deploy failed partway");
        return refused;
    }
    const appRow = (name: string) => ({ ["Name"]: name });

    const progress: string[] = [];
    const printed: string[] = [];
    const answers = (question: string): string => {
        if (question.startsWith("Cloudflare account id")) return pick(cloud.accounts).id;
        if (question.startsWith("Fly organization")) return pick(Object.keys(flight.orgs));
        if (question.startsWith("Choose another")) return `game-${++release}`;
        if (question.startsWith("Fly app name") && chance(0.2)) return "Bad Name";
        return chance(0.5) ? "" : "renamed";
    };
    const env = process.env;
    const tty = [process.stdin.isTTY, process.stdout.isTTY] as const;
    const mocks = [
        spyOn(childProcess, "spawnSync").mockImplementation(((
            command: string,
            args: string[],
            options: { cwd: string; env: NodeJS.ProcessEnv },
        ) => {
            if (command === "flyctl") return flyctl(args, options.cwd);
            if (command === "node") return wrangler(args.slice(1), options.env);
            expect(command).toBe("bun");
            return fails(`bun ${args[0]}`) ? refused : { ...said, stdout: "1.5.0" };
        }) as unknown as typeof childProcess.spawnSync),
        spyOn(cloudflare, "resolveWrangler").mockReturnValue("wrangler"),
        spyOn(fly, "ensureFly").mockResolvedValue("flyctl"),
        spyOn(build, "buildWeb").mockImplementation(async (_project, options) => {
            if (fails("build")) throw new Error("build failed");
            expect(options!.env!.VITE_SHALLOT_SERVER).toBe(
                deploying ? `wss://${deploying}.fly.dev` : undefined,
            );
            mkdirSync(options!.outDir!, { recursive: true });
            writeFileSync(join(options!.outDir!, "index.html"), "game");
        }),
        spyOn(verify, "resolveProjectPlaywright").mockReturnValue("playwright"),
        spyOn(verify, "projectChromium").mockResolvedValue({
            close: async () => {},
        } as unknown as Browser),
        spyOn(verify, "verifyPublishedRooms").mockImplementation(async () => {
            if (fails("rooms")) throw new Error("rooms failed");
            return chance(0.5);
        }),
        spyOn(verify, "verifyPublishedGame").mockImplementation(async () => {
            if (fails("verify")) throw new Error("page failed");
            return { hardware: false, adapter: "fixture" };
        }),
        spyOn(readline, "createInterface").mockImplementation((() => ({
            question: async (question: string) => {
                expect(interactive).toBe(true);
                return answers(question);
            },
            close() {},
        })) as unknown as typeof readline.createInterface),
        spyOn(process.stderr, "write").mockImplementation((text) => {
            progress.push(String(text));
            return true;
        }),
        spyOn(console, "log").mockImplementation((text) => {
            printed.push(String(text));
        }),
    ];

    async function publish(server: boolean, fault?: number | string): Promise<string | undefined> {
        before = manifest();
        expected = manifest();
        const link = before.shallot.publishServer ?? before.shallot.publish?.server;
        calls = [server || link ? "server" : "web"];
        failAt = fault;
        deploying = undefined;
        work = undefined;
        progress.length = 0;
        printed.length = 0;
        process.env = { PATH: env.PATH, HOME: project, ...(interactive ? {} : { CI: "true" }) };
        process.stdin.isTTY = process.stdout.isTTY = interactive;
        const failure = await publishProject(project, undefined, server ? "fly" : undefined).then(
            () => undefined,
            (error: Error) => error,
        );
        // An expectation inside a provider's answer is this test's failure, not the provider's.
        if (failure && /expect\(/.test(failure.message)) throw failure;
        const now = manifest();
        expect(now).toEqual(expected);
        expect(readdirSync(project).sort()).toEqual(["package.json", "server.ts"]);
        if (work) expect(existsSync(work)).toBe(false);
        for (const app of flight.apps.values())
            if (app.ours)
                for (const list of [app.machines, app.ips]) expect(list.length).toBeLessThan(2);
        if (failure) {
            expect(printed).toEqual([]);
            const pending = now.shallot.publishServer;
            if (pending)
                expect(progress.join("")).toContain(`"flyctl" apps destroy ${pending.app}`);
            count(`failed at ${calls.at(-1)}`);
        } else {
            expect(printed).toEqual([`https://${now.shallot.publish!.name}.team.workers.dev`]);
            expect(now.shallot.publishServer).toBeUndefined();
            expect(!!deploying).toBe(server || !!link);
            if (!interactive) {
                // A name publish chose itself is said once, when it is first used.
                const told = progress.join("");
                expect(told.includes("as the Worker name")).toBe(!before.shallot.publish);
                expect(told.includes("as the Fly app name")).toBe(server && !link);
            }
            count("published");
        }
        return failure?.message;
    }
    /** What others do to the accounts between runs. */
    const others: Record<string, () => void> = {
        "sign out": () => {
            if (chance(0.5)) cloud.login = false;
            else flight.login = false;
        },
        "take the Worker": () => cloud.workers.add(`${ACCOUNTS[0]!.id}/game`),
        "take the app": () => {
            if (!flight.apps.has("game"))
                flight.apps.set("game", { ours: false, machines: [], volumes: [], ips: [] });
        },
        "delete the app": () => {
            const link = manifest().shallot;
            flight.apps.delete((link.publishServer ?? link.publish?.server)?.app ?? "");
        },
        "join a team": () => {
            cloud.accounts = ACCOUNTS;
            flight.orgs.studio = "Studio";
        },
        "leave the team": () => {
            cloud.accounts = ACCOUNTS.slice(0, 1);
            delete flight.orgs.studio;
        },
        "add a volume": () => {
            const [app] = flight.apps.values();
            if (app?.ours) app.volumes.push({ ...recorded.volume, id: ADDED });
        },
    };
    try {
        for (let i = 0; i < 6; i++) {
            if (chance(0.25)) others[pick(Object.keys(others))]!();
            interactive = chance(0.4);
            const fault = pick([
                ...[
                    undefined,
                    undefined,
                    "fly deploy --app",
                    "fly deploy --app",
                    "fly ips allocate-v4",
                ],
                ...["wrangler deploy", "build", 2 + Math.floor(random() * 16)],
            ]);
            await publish(chance(0.6), fault);
        }
        // With both providers well again, the next run publishes, unless a first link would take what is not ours.
        cloud.login = flight.login = true;
        others["leave the team"]!();
        for (const app of flight.apps.values())
            app.volumes = app.volumes.filter(({ id }) => id !== ADDED);
        interactive = false;
        const { publish: link, publishServer } = manifest().shallot;
        const server = publishServer ?? link?.server;
        const taken =
            flight.apps.get(server?.app ?? "game")?.ours === false ||
            (!link && cloud.workers.has(`${ACCOUNTS[0]!.id}/game`));
        const failure = await publish(true);
        if (taken) expect(failure).toMatch(/already exists|missing Machine/);
        else expect(failure).toBeUndefined();
    } finally {
        for (const mock of mocks) mock.mockRestore();
        process.env = env;
        [process.stdin.isTTY, process.stdout.isTTY] = tty;
        rmSync(project, { recursive: true, force: true });
    }
}

const ran: Record<string, number> = {};
const SEEDS = Number(process.env.SEEDS ?? 12);
// In parts, since each seed is several publishes' worth of files.
for (let from = 1; from <= SEEDS; from += 4)
    test(`however runs fail and accounts change, publish updates only what the project links, records what it made and recovers: from seed ${from}`, async () => {
        for (let seed = from; seed < from + 4; seed++)
            await play(seed, ran).catch((error: Error) => {
                throw new Error(`seed: ${seed}\n${error.stack}`);
            });
    });

test("those runs reached every path that changes an account", () => {
    if (process.env.SEEDS) console.info(ran);
    expect(Object.keys(ran)).toEqual(
        expect.arrayContaining([
            "app created",
            "deploy failed partway",
            "server updated",
            "Worker created",
            "Worker updated",
            "published",
        ]),
    );
});
