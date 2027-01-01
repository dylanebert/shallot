import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { World } from "../../engine";
import type { AABB, Vec3 } from "./common/records";
import { kernel } from "./kernel/kernel";
import {
    createPhysicsTree,
    createPhysicsTreeProxy,
    destroyPhysicsTree,
    getPhysicsTreeNode,
    getPhysicsTreeStats,
    loadPhysicsTree,
    type PhysicsTree,
    queryClosestPhysicsTree,
    queryPhysicsTree,
    rayCastPhysicsTree,
    rebuildPhysicsTree,
    savePhysicsTree,
    validatePhysicsTree,
} from "./tree";

type Proxy = { box: AABB; category: bigint; user: bigint };
type Model = { tree: PhysicsTree; proxies: Proxy[] };
type Draw = (below: number) => number;

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
function randomBox(random: Draw): AABB {
    const at = v(random(40) - 20, random(40) - 20, random(40) - 20);
    return {
        lowerBound: at,
        upperBound: v(at.x + 1 + random(4), at.y + 1 + random(4), at.z + 1 + random(4)),
    };
}
const overlaps = (a: AABB, b: AABB) =>
    (["x", "y", "z"] as const).every(
        (axis) =>
            a.lowerBound[axis] <= b.upperBound[axis] && b.lowerBound[axis] <= a.upperBound[axis],
    );
function squaredDistance(box: AABB, p: Vec3): number {
    return (["x", "y", "z"] as const).reduce(
        (sum, axis) =>
            sum + Math.max(box.lowerBound[axis] - p[axis], 0, p[axis] - box.upperBound[axis]) ** 2,
        0,
    );
}
/** The fraction at which a ray enters `box`, or infinity. */
function entry(box: AABB, from: Vec3, by: Vec3): number {
    let near = 0;
    let far = 1;
    for (const axis of ["x", "y", "z"] as const) {
        const a = (box.lowerBound[axis] - from[axis]) / by[axis];
        const b = (box.upperBound[axis] - from[axis]) / by[axis];
        near = Math.max(near, Math.min(a, b));
        far = Math.min(far, Math.max(a, b));
    }
    return near <= far ? near : Number.POSITIVE_INFINITY;
}
const all = 0xffffffffffffffffn;
const bitSets = [1n, 2n, 3n, 1n << 40n, (1n << 40n) | 1n, all];

/** Asks a tree every kind of query, and compares each with a scan of what was put in it. */
function check(world: World, { tree, proxies }: Model, random: Draw, inside?: () => void): void {
    const mask = bitSets[random(bitSets.length)]!;
    const requireAllBits = random(2) === 0;
    const passes = ({ category }: Proxy) =>
        requireAllBits ? (category & mask) === mask : (category & mask) !== 0n;
    const filter = { maskBits: mask, requireAllBits };
    const kept = proxies.map((proxy, id) => ({ ...proxy, id })).filter(passes);

    const box = randomBox(random);
    box.upperBound = v(box.lowerBound.x + 15, box.lowerBound.y + 15, box.lowerBound.z + 15);
    const hits: [number, bigint][] = [];
    queryPhysicsTree(
        world,
        tree,
        box,
        (id, user) => {
            inside?.();
            hits.push([id, user]);
            return true;
        },
        filter,
    );
    expect(hits.sort(([a], [b]) => a - b)).toEqual(
        kept.filter((proxy) => overlaps(proxy.box, box)).map(({ id, user }) => [id, user]),
    );
    let stopped = 0;
    queryPhysicsTree(world, tree, box, () => ++stopped < 2, filter);
    expect(stopped).toBe(Math.min(hits.length, 2));

    const origin = v(random(60) - 30.5, random(60) - 30.5, 35);
    const translation = v(random(20) - 10.25, random(20) - 10.25, -70);
    let nearest = Number.POSITIVE_INFINITY;
    let limit = 1;
    rayCastPhysicsTree(
        world,
        tree,
        { origin, translation, maxFraction: 1 },
        (hit) => {
            inside?.();
            expect(hit.userData).toBe(proxies[hit.proxyId]!.user);
            expect(hit.maxFraction).toBeCloseTo(limit, 5);
            const fraction = entry(proxies[hit.proxyId]!.box, origin, translation);
            if (fraction >= nearest || fraction === 0) return -1;
            nearest = limit = fraction;
            return fraction;
        },
        filter,
    );
    expect(nearest).toBe(
        Math.min(
            Number.POSITIVE_INFINITY,
            ...kept.map(({ box: b }) => entry(b, origin, translation)),
        ),
    );

    const point = v(random(50) - 25, random(50) - 25, random(50) - 25);
    const reach = 400;
    let closest = reach;
    const result = queryClosestPhysicsTree(
        world,
        tree,
        point,
        reach,
        (hit) => {
            inside?.();
            expect(hit.userData).toBe(proxies[hit.proxyId]!.user);
            expect(hit.minDistanceSquared).toBe(closest);
            closest = Math.min(closest, squaredDistance(proxies[hit.proxyId]!.box, point));
            return closest;
        },
        filter,
    );
    expect(closest).toBe(Math.min(reach, ...kept.map(({ box: b }) => squaredDistance(b, point))));
    expect(result.distanceSquared).toBe(closest);
}

/** Reads every node, and compares the leaves with what was put in. */
function checkNodes(world: World, { tree, proxies }: Model): void {
    validatePhysicsTree(world, tree);
    const stats = { ...getPhysicsTreeStats(world, tree) };
    expect(stats.proxyCount).toBe(proxies.length);
    const leaves: [number, Proxy["box"], bigint][] = [];
    for (let i = 0; i < stats.nodeCapacity; i++) {
        const node = getPhysicsTreeNode(world, tree, i);
        if (node?.leaf) {
            expect([node.child1, node.child2]).toEqual([-1, -1]);
            leaves.push([node.proxyId, structuredClone(node.bounds), node.userData]);
        } else if (node) {
            expect([node.proxyId, node.userData]).toEqual([-1, 0n]);
            const height = node.height;
            const heights = [node.child1, node.child2].map((child) => {
                const below = getPhysicsTreeNode(world, tree, child)!;
                expect(below.parent).toBe(i);
                return below.height;
            });
            expect(height).toBe(1 + Math.max(...heights));
            if (i === stats.root) expect(height).toBe(stats.height);
        }
    }
    expect(leaves.sort(([a], [b]) => a - b)).toEqual(
        proxies.map(({ box, user }, id) => [id, box, user]),
    );
    expect(() => getPhysicsTreeNode(world, tree, stats.nodeCapacity)).toThrow(
        new Error("physics tree node index out of range"),
    );
}

test("over generated orders, independent trees answer as a scan of what was put in them", () => {
    const seen = {
        create: 0,
        proxy: 0,
        rebuild: 0,
        load: 0,
        destroy: 0,
        grow: 0,
        nested: 0,
        threw: 0,
    };
    for (let seed = 0; seed < 12; seed++) {
        const random = randomFrom(seed);
        const world = new World();
        const models: Model[] = [];
        const add = (): Model => {
            const model = { tree: createPhysicsTree(world, [0, 1, 16][random(3)]!), proxies: [] };
            models.push(model);
            return model;
        };
        add();
        for (let step = 0; step < 40; step++) {
            const model = models[random(models.length)]!;
            const op = random(20);
            if (op < 2) {
                add();
                seen.create++;
            } else if (op < 10) {
                for (let i = random(8); i >= 0; i--) {
                    const proxy = {
                        box: randomBox(random),
                        category: bitSets[random(bitSets.length)]!,
                        user: BigInt(random(1 << 30)) << BigInt(random(34)),
                    };
                    const id = createPhysicsTreeProxy(
                        world,
                        model.tree,
                        proxy.box,
                        proxy.category,
                        proxy.user,
                    );
                    expect(id).toBe(model.proxies.length);
                    model.proxies.push(proxy);
                    seen.proxy++;
                }
            } else if (op < 12) {
                rebuildPhysicsTree(world, model.tree, random(2) === 0);
                seen.rebuild++;
            } else if (op < 15) {
                const image = savePhysicsTree(world, model.tree);
                const kept = image.slice();
                const tree = loadPhysicsTree(world, image);
                models.push({ tree, proxies: [...model.proxies] });
                expect(savePhysicsTree(world, tree)).toEqual(kept);
                seen.load++;
            } else if (op < 16 && models.length > 1) {
                destroyPhysicsTree(world, model.tree);
                models.splice(models.indexOf(model), 1);
                expect(() => getPhysicsTreeStats(world, model.tree)).toThrow(
                    new Error("physics tree is not live in this World"),
                );
                seen.destroy++;
                continue;
            } else if (op < 17) {
                kernel(world).memory.grow(1);
                seen.grow++;
            } else if (op < 18 && model.proxies.length) {
                const error = new Error("stop");
                const everywhere = { lowerBound: v(-99, -99, -99), upperBound: v(99, 99, 99) };
                expect(() =>
                    queryPhysicsTree(world, model.tree, everywhere, () => {
                        throw error;
                    }),
                ).toThrow(error);
                seen.threw++;
            }
            const other = models.find((candidate) => candidate !== model);
            let nested = false;
            check(world, model, random, () => {
                if (nested) return;
                nested = true;
                expect(() => rebuildPhysicsTree(world, model.tree)).toThrow(
                    new Error("physics tree cannot be accessed from its query callback"),
                );
                if (random(3) === 0) kernel(world).memory.grow(1);
                if (!other) return;
                check(world, other, random);
                seen.nested++;
            });
            if (random(4) === 0) checkNodes(world, model);
        }
        for (const model of models) checkNodes(world, model);
        world.dispose();
    }
    for (const [path, count] of Object.entries(seen)) expect(count, path).toBeGreaterThan(8);
});

test("a loaded tree scales its bounds and keeps its ids", () => {
    const world = new World();
    try {
        const tree = createPhysicsTree(world);
        const box = { lowerBound: v(1, 2, 3), upperBound: v(4, 5, 6) };
        createPhysicsTreeProxy(world, tree, box, 1n, 5n);
        const loaded = loadPhysicsTree(world, savePhysicsTree(world, tree), 2);
        expect(getPhysicsTreeNode(world, loaded, 0)).toMatchObject({
            bounds: { lowerBound: v(2, 4, 6), upperBound: v(8, 10, 12) },
            proxyId: 0,
            userData: 5n,
        });
    } finally {
        world.dispose();
    }
});

test("each refused tree argument names what is wrong and leaves the tree usable", () => {
    const world = new World();
    try {
        for (const capacity of [-1, 0.5, 2 ** 31])
            expect(() => createPhysicsTree(world, capacity)).toThrow(
                new Error("physics tree capacity must be a nonnegative 31-bit integer"),
            );
        const tree = createPhysicsTree(world);
        const box = { lowerBound: v(0, 0, 0), upperBound: v(1, 1, 1) };
        const wrong = new Error("physics tree bounds must be finite and ordered");
        for (const axis of ["x", "y", "z"] as const)
            for (const [side, value] of [
                ["lowerBound", 2],
                ["lowerBound", Number.NEGATIVE_INFINITY],
                ["upperBound", 1e300],
                ["upperBound", Number.NaN],
            ] as const) {
                const bad = structuredClone(box);
                bad[side][axis] = value;
                expect(() => createPhysicsTreeProxy(world, tree, bad)).toThrow(wrong);
                expect(() => queryPhysicsTree(world, tree, bad, () => true)).toThrow(wrong);
            }
        const bits = new Error("physics tree bits and user data must be unsigned 64-bit integers");
        for (const value of [-1n, 1n << 64n]) {
            expect(() => createPhysicsTreeProxy(world, tree, box, value)).toThrow(bits);
            expect(() => createPhysicsTreeProxy(world, tree, box, 1n, value)).toThrow(bits);
            expect(() =>
                queryPhysicsTree(world, tree, box, () => true, { maskBits: value }),
            ).toThrow(bits);
        }
        for (const index of [-1, 0.5])
            expect(() => getPhysicsTreeNode(world, tree, index)).toThrow(
                new Error("physics tree node index out of range"),
            );
        const image = savePhysicsTree(world, tree);
        for (const scale of [0, -1, Number.NaN, 1e300, 1e-60])
            expect(() => loadPhysicsTree(world, image, scale)).toThrow(
                new Error("invalid physics tree image or scale"),
            );
        expect(() => loadPhysicsTree(world, image.slice(0, 63))).toThrow(
            new Error("invalid physics tree image or scale"),
        );
        const longer = new Uint8Array(image.length + 80);
        longer.set(image);
        const magic = image.slice();
        magic[0]! ^= 1;
        const word = (offset: number, value: number) => {
            const bad = image.slice();
            new DataView(bad.buffer).setUint32(offset, value, true);
            return bad;
        };
        // Its capacities say 32 nodes and 16 proxies.
        for (const bad of [longer, image.slice(0, -80), magic, word(12, 1), word(44, 0)])
            expect(() => loadPhysicsTree(world, bad)).toThrow(
                new Error("invalid physics tree image"),
            );
        expect(createPhysicsTreeProxy(world, tree, box)).toBe(0);
        let hits = 0;
        queryPhysicsTree(world, tree, box, () => ++hits > 0);
        expect(hits).toBe(1);
    } finally {
        world.dispose();
    }
});
