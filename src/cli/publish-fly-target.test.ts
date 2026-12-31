import { afterAll, afterEach, beforeAll, beforeEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import {
    appendFileSync,
    existsSync,
    mkdtempSync,
    readFileSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import flyInventory from "./fixtures/publish-fly.json";
import { readPublishLink } from "./publish";
import { deployFlyServer, ensureFly, flyOrganizations } from "./publish-fly";

const root = mkdtempSync(join(tmpdir(), "shallot-fly-target-"));
const cli = join(root, "fly");
const { machine, volume } = flyInventory;
const { guest } = machine.config;
const machines = [machine];
const ips = [{ Type: "shared_v4" }, { Type: "v6" }];
const commands = join(root, "commands.jsonl");
/** The pinned flyctl's answers from the account the files beside it describe, and the project's bun. */
function answer(
    command: string,
    args: string[],
    cwd: string,
): { stdout?: string; stderr?: string } {
    if (command === "bun") {
        if (args[0] === "build") writeFileSync(args[args.indexOf("--outfile") + 1]!, "");
        return { stdout: "1.5.0" };
    }
    if (command !== cli) throw new Error(`Unexpected command ${command}`);
    appendFileSync(commands, `${JSON.stringify(args)}\n`);
    const refuse = (stderr: string): never => {
        throw new Error(stderr);
    };
    const app = args[args.indexOf("--app") + 1]!;
    const [noun, verb] = args;
    const image = `registry.fly.io/${app}:${machine.image_ref.tag}`;
    const read = (name: string) => readFileSync(join(root, name), "utf8");
    if (verb === "list" && existsSync(join(root, `fail-${noun}`)))
        refuse(`recorded ${noun} list failure`);
    if (noun === "auth" && verb === "whoami" && read("login") === "missing") refuse("");
    if (noun === "apps") return { stdout: '[{"Name":"occupied"}]' };
    if (noun === "ips" && verb === "list") return { stdout: read("ips.json") };
    if (noun === "volumes") return { stdout: read("volumes.json") };
    if (noun === "orgs") return { stdout: '{"personal":"Personal"}' };
    if (noun === "deploy") {
        if (existsSync(join(root, "fail-deploy"))) refuse("recorded deployment failed");
        return { stderr: existsSync(join(root, "omit-image")) ? "" : `image: ${image}\n` };
    }
    if (noun !== "machine") return {};
    const rows = read("machines.json");
    const config = join(cwd, "fly.toml");
    if (!existsSync(config)) return { stdout: rows };
    const { vm } = Bun.TOML.parse(readFileSync(config, "utf8")) as {
        vm?: { size: string; memory: string }[];
    };
    const size = vm && {
        ["cpu_kind"]: "shared",
        cpus: Number(/^shared-cpu-(\d+)x$/.exec(vm[0]!.size)![1]),
        ["memory_mb"]: Number.parseInt(vm[0]!.memory),
    };
    return {
        stdout: rows
            .replaceAll(JSON.stringify(guest), JSON.stringify(size ?? guest))
            .replaceAll(machine.config.image, image)
            .replaceAll('"repository":"example"', `"repository":"${app}"`),
    };
}
let spawn: ReturnType<typeof spyOn<typeof childProcess, "spawnSync">>;
let stderr: ReturnType<typeof spyOn<typeof process.stderr, "write">>;
beforeAll(() => {
    writeFileSync(join(root, "server.ts"), "export const state = 1;");
    writeFileSync(join(root, "login"), "present");
    writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
    writeFileSync(join(root, "ips.json"), JSON.stringify(ips));
    writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
});
beforeEach(() => {
    stderr = spyOn(process.stderr, "write").mockImplementation(() => true);
    spawn = spyOn(childProcess, "spawnSync").mockImplementation(((
        command: string,
        args: string[],
        { cwd }: { cwd: string },
    ) => {
        try {
            return { status: 0, stdout: "", stderr: "", ...answer(command, args, cwd) };
        } catch (error) {
            return { status: 1, stdout: "", stderr: `${(error as Error).message}\n` };
        }
    }) as unknown as typeof childProcess.spawnSync);
});
afterEach(() => {
    spawn.mockRestore();
    stderr.mockRestore();
});
afterAll(() => rmSync(root, { recursive: true, force: true }));
const ask = async () => {
    throw new Error("Unexpected prompt");
};

test("Fly organizations use the pinned CLI's slug-to-name JSON object", () => {
    expect(flyOrganizations('{"personal":"Personal"}')).toEqual(["personal"]);
    expect(flyOrganizations('{"personal":"Personal","studio":"Studio"}')).toEqual([
        "personal",
        "studio",
    ]);
    for (const invalid of ['"text"', "[]", "{}", "null", '{"personal":false}'])
        expect(() => flyOrganizations(invalid)).toThrow("organizations");
});

test("an absent app deploys with the sole organization without prompting", async () => {
    const token = process.env.FLY_API_TOKEN;
    process.env.FLY_API_TOKEN = "fixture";
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-work-"));
    try {
        await deployFlyServer(
            root,
            work,
            { target: "fly", app: "scratch-app" },
            false,
            false,
            ask,
            cli,
        );
        expect(readFileSync(join(work, "fly.toml"), "utf8")).toContain('app = "scratch-app"');
    } finally {
        rmSync(work, { recursive: true, force: true });
        if (token === undefined) delete process.env.FLY_API_TOKEN;
        else process.env.FLY_API_TOKEN = token;
    }
});

test("an authorized existing app inside the envelope deploys without allocating or releasing resources", async () => {
    const token = process.env.FLY_API_TOKEN;
    process.env.FLY_API_TOKEN = "fixture";
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-existing-"));
    writeFileSync(commands, "");
    try {
        await deployFlyServer(
            root,
            work,
            { target: "fly", app: "occupied" },
            false,
            true,
            ask,
            cli,
        );
        const rows: string[][] = readFileSync(commands, "utf8")
            .trim()
            .split("\n")
            .map((row) => JSON.parse(row));
        expect(rows.map((row) => row.slice(0, 2).join(" "))).toEqual([
            "apps list",
            "volumes list",
            "machine list",
            "ips list",
            "deploy --app",
            "volumes list",
            "machine list",
        ]);
    } finally {
        rmSync(work, { recursive: true, force: true });
        if (token === undefined) delete process.env.FLY_API_TOKEN;
        else process.env.FLY_API_TOKEN = token;
    }
});

async function capturePublish(app: string, authorized: boolean) {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-size-"));
    try {
        await deployFlyServer(root, work, { target: "fly", app }, false, authorized, ask, cli);
        return {
            config: Bun.TOML.parse(readFileSync(join(work, "fly.toml"), "utf8")) as {
                vm?: { size: string; memory: string }[];
            },
            printed: stderr.mock.calls.map(([text]) => String(text)).join(""),
        };
    } finally {
        rmSync(work, { recursive: true, force: true });
    }
}

test("a new app gets the default Machine and prints its cost before deploying", async () => {
    const { config, printed } = await capturePublish("scratch-app", false);
    expect(config.vm).toEqual([{ size: "shared-cpu-4x", memory: "1024mb" }]);
    expect(printed).toContain("shared-cpu-4x with 1 GB, about $0.0122 per hour");
    expect(printed).toContain("$8.78/month if never idle");
    expect(printed).toContain("about 100 KB/s, $0.007 per hour");
    expect(printed).not.toContain("kept at");
});

// The post-deploy check compares the Machine with the size read before the deploy.
test.each([
    ["shared", 1, 256, "6.25%"],
    ["shared", 1, 2048, "6.25%"],
    ["shared", 2, 512, "12.5%"],
    ["shared", 4, 1024, undefined],
    ["shared", 8, 2048, undefined],
    ["performance", 1, 2048, undefined],
    ["performance", 16, 131072, undefined],
] as const)(
    "an update keeps a %s Machine with %d CPUs and %d MB",
    async (kind, cpus, memory, share) => {
        const size = { ["cpu_kind"]: kind, cpus, ["memory_mb"]: memory };
        writeFileSync(
            join(root, "machines.json"),
            JSON.stringify([{ ...machine, config: { ...machine.config, guest: size } }]),
        );
        try {
            const { config, printed } = await capturePublish("occupied", true);
            expect(config.vm).toBeUndefined();
            expect(printed).toBe(
                share
                    ? `Fly Machine kept at shared-cpu-${cpus}x: it sustains ${share} of a CPU core, so a busy game may stutter once its burst is spent. Resize: "${cli}" scale vm shared-cpu-4x --app occupied\n`
                    : "",
            );
        } finally {
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
        }
    },
);

for (const [label, inventory, addresses, reason, inspect] of [
    ["zero Machines", [], ips, "missing Machine", "machine list"],
    [
        "unknown CPU kind",
        [{ ...machines[0], config: { guest: { ...guest, ["cpu_kind"]: "other" } } }],
        ips,
        'config.guest.cpu_kind: expected "shared", got "other"',
        "machine list",
    ],
    [
        "GPU",
        [{ ...machines[0], config: { guest: { ...guest, gpus: 1 } } }],
        ips,
        "config.guest.gpus: expected absent, got 1",
        "machine list",
    ],
    [
        "GPU kind",
        [{ ...machines[0], config: { guest: { ...guest, ["gpu_kind"]: "a100" } } }],
        ips,
        'config.guest.gpu_kind: expected absent, got "a100"',
        "machine list",
    ],
    [
        "missing Machine config",
        [{ id: volume.attached_machine_id }],
        ips,
        "machine.config: expected",
        "machine list",
    ],
    [
        "unmanaged Machine",
        [{ ...machines[0], config: { ...machines[0]!.config, metadata: {} } }],
        ips,
        'config.metadata.fly_platform_version: expected "v2", got absent',
        "machine list",
    ],
    [
        "different process group",
        [
            {
                ...machines[0],
                config: {
                    ...machines[0]!.config,
                    metadata: { ["fly_platform_version"]: "v2", ["fly_process_group"]: "other" },
                },
            },
        ],
        ips,
        'config.metadata.fly_process_group: expected "app", got "other"',
        "machine list",
    ],
    [
        "legacy release command Machine",
        [
            {
                ...machines[0],
                config: {
                    ...machines[0]!.config,
                    metadata: {
                        ...machines[0]!.config.metadata,
                        ["process_group"]: "release_command",
                    },
                },
            },
        ],
        ips,
        'config.metadata.process_group: expected absent, got "release_command"',
        "machine list",
    ],
    ["invalid Machine inventory", {}, ips, "expected an inventory array", "machine list"],
    ["invalid IP inventory", machines, {}, "unrecognized IP inventory", "ips list"],
    ["dedicated IPv4", machines, [...ips, { Type: "v4" }], "IP inventory contains v4", "ips list"],
    [
        "paid egress IP",
        machines,
        [...ips, { Type: "egress_v4" }],
        "IP inventory contains egress_v4",
        "ips list",
    ],
    [
        "paid egress IPv6",
        machines,
        [...ips, { Type: "egress_v6" }],
        "IP inventory contains egress_v6",
        "ips list",
    ],
    [
        "no shared IPv4",
        machines,
        [{ Type: "v6" }],
        "IP inventory must contain one shared IPv4",
        "ips list",
    ],
] as const) {
    test(`authorized existing app refuses ${label} before any build or provider mutation`, async () => {
        const token = process.env.FLY_API_TOKEN;
        process.env.FLY_API_TOKEN = "fixture";
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-refuse-"));
        writeFileSync(commands, "");
        writeFileSync(join(root, "machines.json"), JSON.stringify(inventory));
        writeFileSync(join(root, "ips.json"), JSON.stringify(addresses));
        try {
            const result = deployFlyServer(
                root,
                work,
                { target: "fly", app: "occupied" },
                false,
                true,
                ask,
                cli,
            );
            await expect(result).rejects.toThrow(reason);
            if (inspect === "ips list" || reason === "expected an inventory array")
                await expect(result).rejects.toThrow(`${inspect} --app occupied --json`);
            expect(
                readFileSync(commands, "utf8")
                    .trim()
                    .split("\n")
                    .map((row) => JSON.parse(row))
                    .every(
                        (row) =>
                            ["apps", "machine", "ips", "volumes"].includes(row[0]) &&
                            row[1] === "list",
                    ),
            ).toBe(true);
            expect(existsSync(join(work, "fly.toml"))).toBe(false);
        } finally {
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            writeFileSync(join(root, "ips.json"), JSON.stringify(ips));
            rmSync(work, { recursive: true, force: true });
            if (token === undefined) delete process.env.FLY_API_TOKEN;
            else process.env.FLY_API_TOKEN = token;
        }
    });
}

test("an existing app with missing or mismatched storage is not redeployed", async () => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-volume-refuse-"));
    try {
        for (const [volumes, difference] of [
            [[], "missing volume"],
            [[{ ...volume, ["size_gb"]: 2 }], "volume.size_gb: expected 1, got 2"],
            [[{ ...volume, name: "other" }], 'volume.name: expected "shallot_data", got "other"'],
            [[{ ...volume, region: "ord" }], 'volume.region: expected "iad", got "ord"'],
            [
                [{ ...volume, ["attached_machine_id"]: null }],
                `volume.attached_machine_id: expected "${machine.id}", got null`,
            ],
            [
                [{ ...volume, id: "vol_2n0l9vl2l9pr635a" }],
                'config.mounts[0].volume: expected "vol_2n0l9vl2l9pr635a"',
            ],
        ] as const) {
            writeFileSync(join(root, "volumes.json"), JSON.stringify(volumes));
            writeFileSync(commands, "");
            await expect(
                deployFlyServer(
                    root,
                    work,
                    { target: "fly", app: "occupied" },
                    false,
                    true,
                    ask,
                    cli,
                ),
            ).rejects.toThrow(difference);
            expect(existsSync(join(work, "fly.toml"))).toBe(false);
            expect(readFileSync(commands, "utf8")).not.toContain('"deploy"');
        }
    } finally {
        writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
        rmSync(work, { recursive: true, force: true });
    }
});

test.each([false, true])(
    "preflight reports excess volumes and any excess Machines (Machines: %s)",
    async (extraMachine) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-preflight-"));
        writeFileSync(commands, "");
        writeFileSync(
            join(root, "volumes.json"),
            JSON.stringify([volume, { ...volume, id: "vol_2n0l9vl2l9pr635f" }]),
        );
        if (extraMachine)
            writeFileSync(
                join(root, "machines.json"),
                JSON.stringify([...machines, { ...machines[0], id: "7591857c12836e" }]),
            );
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "occupied" },
                false,
                true,
                ask,
                cli,
            );
            await expect(deployed).rejects.toThrow("vol_2n0l9vl2l9pr635f: $0.15/month");
            await expect(deployed).rejects.toThrow(
                "volumes destroy vol_2n0l9vl2l9pr635f --app occupied",
            );
            if (extraMachine) {
                await expect(deployed).rejects.toThrow("7591857c12836e: about $2.19/month");
                await expect(deployed).rejects.toThrow(
                    "machine destroy 7591857c12836e --app occupied",
                );
            }
            expect(existsSync(join(work, "fly.toml"))).toBe(false);
            expect(readFileSync(commands, "utf8")).not.toMatch(/"(?:deploy|destroy)"/);
        } finally {
            writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    [true, true],
    [true, false],
    [false, true],
])(
    "successful deploy refuses missing resources (volume: %s, Machine: %s)",
    async (missingVolume, missingMachine) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
        if (missingVolume) writeFileSync(join(root, "volumes.json"), "[]");
        if (missingMachine) writeFileSync(join(root, "machines.json"), "[]");
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            );
            if (missingVolume) await expect(deployed).rejects.toThrow("missing volume");
            if (missingMachine) await expect(deployed).rejects.toThrow("missing Machine");
        } finally {
            writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    [
        "oversized volume",
        { ...volume, ["size_gb"]: 10 },
        machines[0],
        "volume.size_gb: expected 1, got 10",
        "$1.50/month",
        `volumes destroy ${volume.id}`,
    ],
    [
        "snapshots on",
        { ...volume, ["auto_backup_enabled"]: true },
        machines[0],
        "volume.auto_backup_enabled: expected false, got true",
        "$0.15/month",
        `volumes destroy ${volume.id}`,
    ],
    [
        "unattached volume",
        { ...volume, ["attached_machine_id"]: null },
        machines[0],
        `volume.attached_machine_id: expected "${machine.id}", got null`,
        "$0.15/month",
        `volumes destroy ${volume.id}`,
    ],
    [
        "wrong Machine size",
        volume,
        {
            ...machines[0],
            config: { ...machines[0]!.config, guest: { ...guest, ["memory_mb"]: 512 } },
        },
        "config.guest.cpus: expected 4, got 1",
        "$3.69/month",
        `machine destroy ${machines[0]!.id}`,
    ],
] as const)(
    "successful deploy refuses an envelope mismatch: %s",
    async (_label, volumeRow, machine, difference, cost, command) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
        writeFileSync(join(root, "volumes.json"), JSON.stringify([volumeRow]));
        writeFileSync(join(root, "machines.json"), JSON.stringify([machine]));
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            );
            await expect(deployed).rejects.toThrow(difference);
            await expect(deployed).rejects.toThrow(cost);
            await expect(deployed).rejects.toThrow(`${command} --app scratch-app`);
        } finally {
            writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    ["auto_destroy", true],
    ["future_provider_field", 42],
] as const)("successful deploy refuses added Machine config field %s", async (field, value) => {
    writeFileSync(
        join(root, "machines.json"),
        JSON.stringify([{ ...machines[0], config: { ...machines[0]!.config, [field]: value } }]),
    );
    try {
        for (const app of ["scratch-app", "occupied"]) {
            const work = mkdtempSync(join(tmpdir(), "shallot-fly-config-difference-"));
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app },
                false,
                app === "occupied",
                ask,
                cli,
            );
            await expect(deployed).rejects.toThrow(
                `${machine.id}: machine.config.${field}: expected absent, got ${value}`,
            );
            await expect(deployed).rejects.toThrow(
                `${machine.id}: about ${app === "occupied" ? "$2.19" : "$8.78"}/month`,
            );
            await expect(deployed).rejects.toThrow(`machine destroy ${machine.id} --app ${app}`);
            rmSync(work, { recursive: true, force: true });
        }
    } finally {
        writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
    }
});

test.each(["occupied", "scratch-app"])(
    "publish refuses a stopped cordoned Machine on %s",
    async (app) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-cordoned-"));
        const existing = app === "occupied";
        writeFileSync(commands, "");
        writeFileSync(
            join(root, "machines.json"),
            JSON.stringify([{ ...machine, state: "stopped", cordoned: true }]),
        );
        try {
            await expect(
                deployFlyServer(root, work, { target: "fly", app }, false, existing, ask, cli),
            ).rejects.toThrow(`${machine.id}: machine.cordoned: expected false, got true`);
            expect(readFileSync(commands, "utf8").includes('"deploy"')).toBe(!existing);
        } finally {
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    ["occupied", "failed"],
    ["scratch-app", "failed"],
    ["occupied", "future-state"],
    ["scratch-app", "future-state"],
] as const)("publish refuses non-routable lifecycle state on %s: %s", async (app, state) => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-machine-state-"));
    const existing = app === "occupied";
    writeFileSync(commands, "");
    writeFileSync(join(root, "machines.json"), JSON.stringify([{ ...machine, state }]));
    try {
        const deployed = deployFlyServer(
            root,
            work,
            { target: "fly", app },
            false,
            existing,
            ask,
            cli,
        );
        await expect(deployed).rejects.toThrow(
            `${machine.id}: machine.state: expected one of started, stopped, suspended, got "${state}"`,
        );
        await expect(deployed).rejects.toThrow(`machine destroy ${machine.id} --app ${app}`);
        expect(readFileSync(commands, "utf8").includes('"deploy"')).toBe(!existing);
    } finally {
        writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
        rmSync(work, { recursive: true, force: true });
    }
});

test.each(["stopped", "suspended"])(
    "publish accepts proxy-wakeable Machine state: %s",
    async (state) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-machine-state-"));
        writeFileSync(join(root, "machines.json"), JSON.stringify([{ ...machine, state }]));
        try {
            await deployFlyServer(
                root,
                work,
                { target: "fly", app: "occupied" },
                false,
                true,
                ask,
                cli,
            );
        } finally {
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    [
        "config.image",
        {
            ...machine,
            config: { ...machine.config, image: "registry.fly.io/other-app:other-server" },
        },
    ],
    ["image_ref", { ...machine, ["image_ref"]: null }],
    [
        "image_ref.tag",
        { ...machine, ["image_ref"]: { ...machine.image_ref, tag: "unrelated-release" } },
    ],
] as const)("post-deploy refuses a Machine with mismatched %s", async (field, row) => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-release-image-"));
    writeFileSync(join(root, "machines.json"), JSON.stringify([row]));
    try {
        await expect(
            deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            ),
        ).rejects.toThrow(`${machine.id}: machine.${field}: expected`);
    } finally {
        writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
        rmSync(work, { recursive: true, force: true });
    }
});

test("post-deploy refuses missing release image evidence", async () => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-release-image-"));
    const flag = join(root, "omit-image");
    writeFileSync(flag, "");
    try {
        await expect(
            deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            ),
        ).rejects.toThrow('Fly deploy did not report one release image for "scratch-app"');
    } finally {
        rmSync(flag, { force: true });
        rmSync(work, { recursive: true, force: true });
    }
});

test("an attached volume with scheduled snapshots enabled refuses before deploy", async () => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-snapshots-"));
    writeFileSync(
        join(root, "volumes.json"),
        JSON.stringify([{ ...volume, ["auto_backup_enabled"]: true }]),
    );
    try {
        await expect(
            deployFlyServer(root, work, { target: "fly", app: "occupied" }, false, true, ask, cli),
        ).rejects.toThrow("volume.auto_backup_enabled: expected false, got true");
        expect(existsSync(join(work, "fly.toml"))).toBe(false);
    } finally {
        writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
        rmSync(work, { recursive: true, force: true });
    }
});

test.each([false, true])(
    "a Fly deploy that leaves two volumes reports both, bill and deletion commands (deploy failure: %s)",
    async (failed) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
        writeFileSync(commands, "");
        const failFlag = join(root, "fail-deploy");
        if (failed) writeFileSync(failFlag, "");
        writeFileSync(
            join(root, "volumes.json"),
            JSON.stringify([volume, { ...volume, id: "vol_2n0l9vl2l9pr635f" }]),
        );
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            );
            await expect(deployed).rejects.toThrow("2 volumes");
            await expect(deployed).rejects.toThrow("vol_2n0l9vl2l9pr635d: $0.15/month");
            await expect(deployed).rejects.toThrow("vol_2n0l9vl2l9pr635f: $0.15/month");
            await expect(deployed).rejects.toThrow(
                "volumes destroy vol_2n0l9vl2l9pr635d --app scratch-app",
            );
            await expect(deployed).rejects.toThrow(
                "volumes destroy vol_2n0l9vl2l9pr635f --app scratch-app",
            );
            if (failed) await expect(deployed).rejects.toThrow("recorded deployment failed");
            const calls = readFileSync(commands, "utf8")
                .trim()
                .split("\n")
                .map((line) => JSON.parse(line));
            expect(calls.slice(-3).map((args) => args[0])).toEqual([
                "deploy",
                "volumes",
                "machine",
            ]);
            expect(calls.some((args) => args.includes("destroy"))).toBe(false);
        } finally {
            rmSync(failFlag, { force: true });
            writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    ["machine", "vol_2n0l9vl2l9pr635d", "vol_2n0l9vl2l9pr635f"],
    ["volumes", "7591857c12836d", "7591857c12836e"],
])(
    "a failed %s list still reports both resources from the other list",
    async (failed, first, second) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
        const failFlag = join(root, `fail-${failed}`);
        writeFileSync(failFlag, "");
        writeFileSync(
            join(root, "volumes.json"),
            JSON.stringify([volume, { ...volume, id: "vol_2n0l9vl2l9pr635f" }]),
        );
        writeFileSync(
            join(root, "machines.json"),
            JSON.stringify([...machines, { ...machines[0], id: "7591857c12836e" }]),
        );
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            );
            await expect(deployed).rejects.toThrow(`recorded ${failed} list failure`);
            await expect(deployed).rejects.toThrow(`${first}:`);
            await expect(deployed).rejects.toThrow(`${second}:`);
        } finally {
            rmSync(failFlag, { force: true });
            writeFileSync(join(root, "volumes.json"), JSON.stringify([volume]));
            writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test.each([
    ["machine", [null]],
    ["volumes", [null, volume]],
    ["machine", [{ ...machine, region: 4 }]],
    ["machine", [{ ...machine, config: null }]],
    ["machine", [{ ...machine, config: { guest: "shared" } }]],
    ["machine", [{ ...machine, config: { guest: { ...guest, cpus: 0 } } }]],
    ["machine", [{ ...machine, config: { guest: { ...guest, ["memory_mb"]: "256" } } }]],
    ["volumes", [volume, { ...volume, id: "vol_2n0l9vl2l9pr635e", ["size_gb"]: -1 }]],
    ["volumes", [volume, { ...volume, id: "arbitrary-token" }]],
    ["machine", [...machines, { ...machines[0], id: "arbitrary-token" }]],
] as const)(
    "malformed %s rows make the count unknown without hiding valid rows (%j)",
    async (kind, rows) => {
        const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
        const path = join(root, kind === "machine" ? "machines.json" : "volumes.json");
        const original = readFileSync(path, "utf8");
        writeFileSync(path, JSON.stringify(rows));
        try {
            const deployed = deployFlyServer(
                root,
                work,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                cli,
            );
            const error = await deployed.then(
                () => "",
                (error: unknown) => String(error),
            );
            expect(error).toContain(`${kind === "machine" ? "Machine" : "volume"} count unknown`);
            expect(error).toContain(`${volume.id}: $0.15/month`);
            if (rows.length > 1) expect(error).toContain(`${machines[0]!.id}: about $8.78/month`);
            expect(error).not.toContain("$-0.15");
            expect(error).not.toContain("destroy arbitrary-token");
        } finally {
            writeFileSync(path, original);
            rmSync(work, { recursive: true, force: true });
        }
    },
);

test("a Fly deploy that leaves two Machines names both and the always-on cost", async () => {
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-post-deploy-"));
    writeFileSync(
        join(root, "machines.json"),
        JSON.stringify([...machines, { ...machines[0], id: "7591857c12836e" }]),
    );
    try {
        const deployed = deployFlyServer(
            root,
            work,
            { target: "fly", app: "scratch-app" },
            false,
            false,
            ask,
            cli,
        );
        await expect(deployed).rejects.toThrow("2 Machines");
        await expect(deployed).rejects.toThrow("7591857c12836d: about $8.78/month");
        await expect(deployed).rejects.toThrow("7591857c12836e: about $8.78/month");
        await expect(deployed).rejects.toThrow("machine destroy 7591857c12836d --app scratch-app");
        await expect(deployed).rejects.toThrow("machine destroy 7591857c12836e --app scratch-app");
    } finally {
        writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
        rmSync(work, { recursive: true, force: true });
    }
});

test("a Machine whose price publish cannot compute is reported without one", async () => {
    const other = (id: string, changes: object) => ({
        ...machine,
        id,
        config: { ...machine.config, guest: { ...guest, ...changes } },
    });
    writeFileSync(
        join(root, "machines.json"),
        JSON.stringify([
            other("7591857c12836a", { ["cpu_kind"]: "performance", ["memory_mb"]: 2048 }),
            other("7591857c12836b", { gpus: 1 }),
            { ...machine, id: "7591857c12836c", region: "ord" },
        ]),
    );
    const work = mkdtempSync(join(tmpdir(), "shallot-fly-price-"));
    try {
        const link = { target: "fly", app: "occupied" } as const;
        const error = await deployFlyServer(root, work, link, false, true, ask, cli).then(
            () => "",
            (error: Error) => error.message,
        );
        for (const id of ["a", "b", "c"])
            expect(error).toContain(`7591857c12836${id}: monthly compute depends on size`);
    } finally {
        writeFileSync(join(root, "machines.json"), JSON.stringify(machines));
        rmSync(work, { recursive: true, force: true });
    }
});

test("server links retain Fly and reject malformed targets and app names", () => {
    const path = join(root, "package.json");
    const server = { target: "fly", app: "scratch-app" } as const;
    const link = { target: "cloudflare", name: "game", accountId: "a".repeat(32), server } as const;
    writeFileSync(path, JSON.stringify({ shallot: { publish: link } }));
    expect(readPublishLink(root)).toEqual(link);
    for (const invalid of [
        { target: "other", app: "scratch-app" },
        { target: "fly", app: "../bad" },
        { target: "fly", app: ["scratch-app"] },
        null,
    ]) {
        writeFileSync(path, JSON.stringify({ shallot: { publish: { ...link, server: invalid } } }));
        expect(() => readPublishLink(root)).toThrow("shallot.publish.server");
    }
    writeFileSync(
        path,
        JSON.stringify({ shallot: { publish: { target: "itch", name: "user/game", server } } }),
    );
    expect(readPublishLink(root)?.server).toEqual(server);
    writeFileSync(path, JSON.stringify({ shallot: { publish: { server } } }));
    expect(() => readPublishLink(root)).toThrow("Invalid shallot.publish");
});

test("a first Fly link refuses an existing app without building or changing project files", async () => {
    const token = process.env.FLY_API_TOKEN;
    process.env.FLY_API_TOKEN = "fixture";
    try {
        const before = readFileSync(join(root, "package.json"), "utf8");
        await expect(
            deployFlyServer(root, root, { target: "fly", app: "occupied" }, false, false, ask, cli),
        ).rejects.toThrow("already exists");
        expect(readFileSync(join(root, "package.json"), "utf8")).toBe(before);
    } finally {
        if (token === undefined) delete process.env.FLY_API_TOKEN;
        else process.env.FLY_API_TOKEN = token;
    }
});

test("missing Fly login in a terminal runs login before app checks", async () => {
    const token = process.env.FLY_API_TOKEN;
    delete process.env.FLY_API_TOKEN;
    writeFileSync(join(root, "login"), "missing");
    writeFileSync(commands, "");
    try {
        await expect(
            deployFlyServer(root, root, { target: "fly", app: "occupied" }, true, false, ask, cli),
        ).rejects.toThrow("already exists");
        const calls = readFileSync(commands, "utf8")
            .trim()
            .split("\n")
            .map((line) => JSON.parse(line));
        expect(calls).toEqual([
            ["auth", "whoami"],
            ["auth", "login"],
            ["apps", "list", "--json"],
        ]);
    } finally {
        if (token !== undefined) process.env.FLY_API_TOKEN = token;
    }
});

test("project Fly configuration refuses before login or remote commands", async () => {
    const project = mkdtempSync(join(tmpdir(), "shallot-fly-config-"));
    try {
        writeFileSync(join(project, "fly.toml"), "creator config");
        await expect(
            deployFlyServer(
                project,
                root,
                { target: "fly", app: "scratch-app" },
                false,
                false,
                ask,
                "must-not-run",
            ),
        ).rejects.toThrow("Fly config found");
    } finally {
        rmSync(project, { recursive: true, force: true });
    }
});

test("a flyctl archive with the wrong release hash never extracts or runs", async () => {
    const cache = process.env.XDG_CACHE_HOME;
    process.env.XDG_CACHE_HOME = join(root, "cache");
    try {
        await expect(
            ensureFly("Linux_x86_64", "data:application/octet-stream,not-flyctl"),
        ).rejects.toThrow("SHA-256");
    } finally {
        if (cache === undefined) delete process.env.XDG_CACHE_HOME;
        else process.env.XDG_CACHE_HOME = cache;
    }
});
