import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { PhysicsAssets } from "./assets";

test("over generated orders, a handle reads its own asset while it lives, assets are visited as added, and a restore replays what followed", () => {
    for (let seed = 1; seed <= 60; seed++) {
        const draw = randomFrom(seed);
        const log: string[] = [];
        const check = (what: string, got: unknown, want: unknown) => {
            if (!Bun.deepEquals(got, want))
                expect(got, `${what}; seed ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(
                    want,
                );
        };
        const assets = new PhysicsAssets<{ name: string }>(({ name }) => {
            if (name === "refused") throw new Error("refused");
        });
        let model = new Map<number, { name: string }>();
        const seen = new Set<number>();
        const images: { image: ReturnType<typeof assets.snapshot>; model: typeof model }[] = [];
        for (let step = 0; step < 60; step++) {
            const action = draw(14);
            const some = [...seen][draw(Math.max(1, seen.size))];
            if (action < 5) {
                const value = { name: "same" };
                const handle = assets.add(value);
                log.push(`add ${handle}`);
                check("a handle is new among the live", model.has(handle), false);
                model.set(handle, value);
                seen.add(handle);
            } else if (action === 5) {
                log.push("refuse");
                expect(() => assets.add({ name: "refused" })).toThrow("refused");
            } else if (action < 9 && some !== undefined) {
                log.push(`remove ${some}`);
                check("a removal gives back the asset", assets.remove(some), model.get(some));
                model.delete(some);
            } else if (action === 9) {
                log.push("remove while visiting");
                const visited: number[] = [];
                const want = [...model.keys()];
                for (const [handle] of assets.entries()) {
                    visited.push(handle);
                    if (draw(2)) {
                        assets.remove(handle);
                        model.delete(handle);
                    }
                }
                check("every asset is visited", visited, want);
            } else if (action === 10 && draw(3) === 0) {
                log.push("clear");
                assets.clear();
                model.clear();
            } else if (action === 11) {
                log.push("snapshot");
                images.push({ image: assets.snapshot(), model: new Map(model) });
            } else if (action > 11 && images.length > 0) {
                log.push("restore");
                const then = images[draw(images.length)]!;
                assets.restore(then.image);
                model = new Map(then.model);
                const next = assets.add({ name: "probe" });
                assets.restore(then.image);
                check("a restore repeats the next handle", assets.add({ name: "probe" }), next);
                assets.restore(then.image);
            }
            for (const handle of seen) {
                check(`${handle} reads its asset`, assets.get(handle), model.get(handle));
                check(`${handle} is live or not`, assets.has(handle), model.has(handle));
            }
            check("the order is as added", [...assets.entries()], [...model]);
            check("and so are the values", [...assets], [...model.values()]);
            check("and the count", assets.size, model.size);
        }
    }
});
