import { afterEach, expect, test } from "bun:test";
import { Body, BodyType, Shape } from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import { hashPhysics, StandardPhysicsPlugin } from "../../standard/physics";
import { Time, type World } from "../ecs";
import { type App, createApp } from "./index";

const apps: App[] = [];
afterEach(() => {
    for (const app of apps.splice(0)) app.dispose();
});

/** An app with one body falling from `y`. */
async function falling(y: number): Promise<App> {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    apps.push(app);
    const eid = app.world.create();
    app.world.add(eid, Transform, { translation: [0, y, 0] });
    app.world.add(eid, Body, { type: BodyType.Dynamic });
    app.world.add(eid, Shape);
    return app;
}

/** The solver's state and the placement it publishes, after one more step. */
function step(world: World) {
    world.step(Time.FIXED_DT);
    const { translation, linearVelocity } = world.storage(GlobalTransform);
    const [eid] = world.query([Body]);
    return [
        hashPhysics(world),
        ...translation.read(eid!, new Float32Array(4)),
        ...linearVelocity.read(eid!, new Float32Array(4)),
    ];
}

test("physics apps that step between one another, and one built after another's disposal, each move as they would alone", async () => {
    const alone = async (y: number) => {
        const app = await falling(y);
        const states = Array.from({ length: 8 }, () => step(app.world));
        app.dispose();
        return states;
    };
    const [low, high] = [await alone(2), await alone(20)];
    expect(low).not.toEqual(high);
    const first = await falling(2);
    const second = await falling(20);
    for (let i = 0; i < 4; i++) {
        expect(step(first.world)).toEqual(low[i]!);
        expect(step(second.world)).toEqual(high[i]!);
    }
    first.dispose();
    const third = await falling(2);
    for (let i = 0; i < 4; i++) {
        expect(step(second.world)).toEqual(high[4 + i]!);
        expect(step(third.world)).toEqual(low[i]!);
    }
});
