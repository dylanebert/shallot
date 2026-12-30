import { expect, test } from "bun:test";
import { component, f32 } from "./component";
import { World } from "./world";

const Companion = component("membership-companion", { v: f32 }, { defaults: () => ({ v: 2 }) });
const Held = component(
    "membership-held",
    { v: f32, w: f32 },
    { defaults: () => ({ v: 7, w: 8 }), requires: [Companion] },
);
const Other = component("membership-other", { v: f32 });

function registered(): World {
    const world = new World();
    world.registry.register(Companion);
    world.registry.register(Held);
    world.registry.register(Other);
    return world;
}

test("an attachment observer reads the added values, defaults and required companions", () => {
    const world = registered();
    const held = world.storage(Held);
    const companion = world.storage(Companion);
    const seen: number[][] = [];
    world.observeMembership(Held, (eid, present) => {
        if (present)
            seen.push([
                held.v.get(eid),
                held.w.get(eid),
                Number(world.has(eid, Companion)),
                companion.v.get(eid),
            ]);
    });
    const order: string[] = [];
    world.observeMembership(Companion, (eid) => order.push(`Companion ${held.v.get(eid)}`));
    world.observeMembership(Held, () => order.push("Held"));

    world.add(world.create(), Held, { v: 3 });
    world.add(world.create(), Held);

    expect(seen).toEqual([
        [3, 8, 1, 2],
        [7, 8, 1, 2],
    ]);
    expect(order).toEqual(["Companion 3", "Held", "Companion 7", "Held"]);
});

const Failing = component(
    "membership-failing",
    { v: f32 },
    {
        defaults: () => {
            throw new Error("failing defaults");
        },
    },
);
const Parent = component("membership-parent", { v: f32 }, { requires: [Failing, Companion] });

test("an attachment that throws is undone without notifying", () => {
    const world = registered();
    world.registry.register(Failing);
    world.registry.register(Parent);
    const parents = world.query([Parent]);
    const others = world.query([Other]);
    const notified: string[] = [];
    for (const [name, c] of [
        ["Parent", Parent],
        ["Failing", Failing],
        ["Companion", Companion],
        ["Other", Other],
    ] as const)
        world.observeMembership(c, (_eid, present) => notified.push(`${name} ${present}`));
    const eid = world.create();

    expect(() => world.add(eid, Parent, { v: 3 })).toThrow("failing defaults");
    const values = {
        v: 4,
        get w(): number {
            throw new Error("failing value");
        },
    };
    expect(() => world.add(eid, Other, values as { v: number })).toThrow("failing value");

    expect(notified).toEqual([]);
    expect([world.has(eid, Parent), world.has(eid, Failing), world.has(eid, Companion)]).toEqual([
        false,
        false,
        false,
    ]);
    expect([world.has(eid, Other), [...parents], [...others]]).toEqual([false, [], []]);
    expect([world.storage(Parent).v.get(eid), world.storage(Other).v.get(eid)]).toEqual([0, 0]);
    world.remove(eid, Parent);
    world.remove(eid, Other);
    expect(notified).toEqual([]);
});

test("prepared insertion supplies transitive requirements before their membership notification", () => {
    const Middle = component(
        "prepared-middle",
        { v: f32 },
        {
            defaults: () => ({ v: 5 }),
            requires: [Failing],
        },
    );
    const Root = component("prepared-root", { v: f32 }, { requires: [Middle, Companion] });
    const world = registered();
    for (const c of [Root, Middle, Failing]) world.registry.register(c);
    const eid = world.create();
    const observed: number[] = [];
    world.observeMembership(Failing, (id) => observed.push(world.storage(Failing).v.get(id)));
    world.addPrepared(eid, Root, (c) => {
        if (c === Root) world.storage(Root).v.set(eid, 8);
        else if (c === Failing) world.storage(Failing).v.set(eid, 13);
        else return false;
        return true;
    });
    expect(world.get(eid, Root)).toEqual({ v: 8 });
    expect(world.get(eid, Middle)).toEqual({ v: 5 });
    expect(world.get(eid, Companion)).toEqual({ v: 2 });
    expect(observed).toEqual([13]);
    world.dispose();
});

test("a change completes for every observer when an observer's error propagates", () => {
    for (const end of ["remove", "destroy"] as const) {
        const world = registered();
        const holders = world.query([Other]);
        const eid = world.create();
        world.add(eid, Other, { v: 42 });
        world.observeMembership(Other, () => {
            throw new Error("observer fails");
        });
        const later: boolean[] = [];
        world.observeMembership(Other, (_eid, present) => later.push(present));

        expect(() => (end === "remove" ? world.remove(eid, Other) : world.destroy(eid))).toThrow(
            "observer fails",
        );

        expect(later).toEqual([false]);
        expect([world.has(eid, Other), [...holders], world.storage(Other).v.get(eid)]).toEqual([
            false,
            [],
            0,
        ]);
        expect(world.exists(eid)).toBe(end === "remove");
    }
});

test("a restore observer's error propagates after every change and participant is restored", () => {
    const world = registered();
    const recovered: string[] = [];
    world.registerRecovery("Membership", {
        snapshot: () => "image",
        restore: (state) => recovered.push(state),
    });
    const first = world.create();
    const second = world.create();
    world.add(first, Other);
    world.add(second, Other);
    const image = world.snapshot();
    world.remove(first, Other);
    world.remove(second, Other);
    world.observeMembership(Other, (eid) => {
        if (eid === first) throw new Error("first restored eid fails");
    });
    const seen: number[] = [];
    world.observeMembership(Other, (eid) => seen.push(eid));

    expect(() => world.restore(image)).toThrow("first restored eid fails");

    expect(seen).toEqual([first, second]);
    expect([world.has(first, Other), world.has(second, Other)]).toEqual([true, true]);
    expect(recovered).toEqual(["image"]);
});
