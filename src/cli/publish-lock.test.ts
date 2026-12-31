import { expect, spyOn, test } from "bun:test";
import * as fs from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { seededRandom } from "../extras/multiplayer/link";
import { acquireFlyPublishLock } from "./publish-lock";

const LOCK = ".shallot-fly-publish.lock";
const CALLS = [
    "mkdtempSync",
    "writeFileSync",
    "renameSync",
    "lstatSync",
    "readdirSync",
    "unlinkSync",
    "rmdirSync",
    "rmSync",
] as const;

class Crash extends Error {}

/** A publish process as the lock sees it: its PID, whether it lives, and what it holds. */
interface Publisher {
    pid: number;
    alive: boolean;
    /** Its PID belongs to another user, whose processes a signal may not reach. */
    foreign: boolean;
    release?: () => void;
    /** Handles it already released, which must not touch a later holder's lock. */
    spent: (() => void)[];
}

/**
 * Several publishes of one project on a real directory. Each file system call of one is a point where
 * another can run, or where the process can die, so a schedule is the calls' interleaving.
 */
function play(seed: number, ran: Record<string, number>): void {
    const random = seededRandom(seed);
    const chance = (p: number) => random() < p;
    const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;
    const count = (name: string) => {
        ran[name] = (ran[name] ?? 0) + 1;
    };
    const real = { ...fs };
    const project = real.mkdtempSync(join(tmpdir(), "shallot-lock-"));
    const own = process.pid;
    const host = process as { pid: number };
    const publishers: Publisher[] = [];
    const running: Publisher[] = [];
    /** Everyone who may have had the lock since each open attempt began. */
    const attempts: Set<number>[] = [];
    let pid = 100;
    let quiet = false;
    const holders = () => publishers.filter(({ alive, release }) => alive && release);
    const held = (publisher: Publisher) => {
        for (const seen of attempts) seen.add(publisher.pid);
    };

    function as(publisher: Publisher, act: () => void): void {
        running.push(publisher);
        host.pid = publisher.pid;
        try {
            act();
        } catch (error) {
            if (!(error instanceof Crash)) throw error;
            count("crash inside a call");
        } finally {
            running.pop();
            host.pid = running.at(-1)?.pid ?? own;
        }
    }
    function acquire(): void {
        const publisher: Publisher = { pid: pid++, alive: true, foreign: chance(0.2), spent: [] };
        publishers.push(publisher);
        const seen = new Set([...holders(), ...running].map((each) => each.pid));
        attempts.push(seen);
        as(publisher, () => {
            let release: () => void;
            try {
                release = acquireFlyPublishLock(project);
            } catch (error) {
                if (error instanceof Crash) throw error;
                const named = /already running for this project \(PID (\d+)\)/.exec(String(error));
                if (!named) throw error;
                // A refusal names a publish that had the lock at some point of the attempt.
                expect(seen).toContain(Number(named[1]));
                count("refused");
                return;
            }
            expect(holders()).toEqual([]);
            publisher.release = release;
            held(publisher);
            count(attempts.length > 1 ? "acquired inside another's call" : "acquired");
        });
        attempts.pop();
    }
    function release(): void {
        const publisher = pick(holders().filter((holder) => !running.includes(holder)));
        if (!publisher) return;
        const { release } = publisher;
        // The lock is gone partway through the release.
        publisher.release = undefined;
        publisher.spent.push(release!);
        as(publisher, release!);
    }
    function again(): void {
        const publisher = pick(
            publishers.filter(({ alive, spent }) => alive && spent.length && !running.length),
        );
        if (!publisher) return;
        count("released twice");
        as(publisher, publisher.spent[0]!);
    }
    function crash(): void {
        const publisher = pick(holders().filter((holder) => !running.includes(holder)));
        if (publisher) publisher.alive = false;
    }
    const step = () => pick([acquire, acquire, acquire, release, release, crash, again])();

    const spies = CALLS.map((name) =>
        spyOn(fs, name).mockImplementation(((...args: unknown[]) => {
            const self = running.at(-1);
            if (self && !self.alive) throw new Crash();
            if (self && !quiet && running.length < 3 && chance(0.12)) step();
            if (self && !quiet && chance(0.01)) {
                self.alive = false;
                throw new Crash();
            }
            return (real[name] as (...args: unknown[]) => unknown)(...args);
        }) as never),
    );
    const kill = spyOn(process, "kill").mockImplementation((target) => {
        const publisher = publishers.find((each) => each.pid === target);
        if (publisher?.alive && !publisher.foreign) return true;
        throw Object.assign(new Error("kill"), { code: publisher?.alive ? "EPERM" : "ESRCH" });
    });
    try {
        for (let i = 0; i < 12; i++) step();
        quiet = true;
        while (holders().length) release();
        // Whatever crashed, the next publish gets the lock and gives it back.
        acquire();
        release();
        expect(publishers.at(-1)!.spent).toHaveLength(1);
        const left = real.readdirSync(project);
        expect(left).not.toContain(LOCK);
        if (publishers.every(({ alive }) => alive)) expect(left).toEqual([]);
    } finally {
        for (const spy of [...spies, kill]) spy.mockRestore();
        host.pid = own;
        real.rmSync(project, { recursive: true, force: true });
    }
}

test("overlapping, crashing and repeated publishes leave at most one lock holder and never a lasting lock", () => {
    const ran: Record<string, number> = {};
    for (let seed = 1; seed <= Number(process.env.SEEDS ?? 20); seed++)
        try {
            play(seed, ran);
        } catch (error) {
            throw new Error(`seed: ${seed}\n${(error as Error).stack}`);
        }
    if (process.env.SEEDS) console.info(ran);
    for (const path of [
        "acquired",
        "acquired inside another's call",
        "refused",
        "released twice",
        "crash inside a call",
    ])
        expect(ran[path], path).toBeGreaterThan(0);
});

test("a lock publish did not write is refused with its path, and kept", () => {
    const project = fs.mkdtempSync(join(tmpdir(), "shallot-lock-"));
    const lock = join(project, LOCK);
    try {
        for (const entries of [["12-short"], ["0-abcdef"], ["2147483648-abcdef"], ["a", "b"]]) {
            fs.mkdirSync(lock);
            for (const entry of entries) fs.writeFileSync(join(lock, entry), "");
            expect(() => acquireFlyPublishLock(project)).toThrow(
                `remove the lock directory: ${lock}`,
            );
            expect(fs.readdirSync(lock).sort()).toEqual(entries);
            fs.rmSync(lock, { recursive: true });
        }
        fs.writeFileSync(lock, "not a directory");
        const rename = spyOn(fs, "renameSync");
        try {
            expect(() => acquireFlyPublishLock(project)).toThrow("Invalid Fly publish lock");
            // Windows would replace the file, where other hosts refuse to.
            expect(rename).not.toHaveBeenCalled();
        } finally {
            rename.mockRestore();
        }
        expect(fs.readdirSync(project)).toEqual([LOCK]);
        expect(fs.readFileSync(lock, "utf8")).toBe("not a directory");
    } finally {
        fs.rmSync(project, { recursive: true, force: true });
    }
});

test("a project publish cannot write to ends with the host's own error and nothing left behind", () => {
    const project = fs.mkdtempSync(join(tmpdir(), "shallot-lock-"));
    const rename = spyOn(fs, "renameSync").mockImplementationOnce(() => {
        throw Object.assign(new Error("read-only"), { code: "EROFS" });
    });
    try {
        expect(() => acquireFlyPublishLock(project)).toThrow("read-only");
        expect(fs.readdirSync(project)).toEqual([]);
    } finally {
        rename.mockRestore();
        fs.rmSync(project, { recursive: true, force: true });
    }
});
