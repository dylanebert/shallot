import {
    Camera,
    capsule,
    Devices,
    DirectionalLight,
    GlobalAmbientLight,
    lookAtRotation,
    Materials,
    Meshes,
    MeshInstance,
    MeshMaterial,
    type Plugin,
    StandardMaterial,
    StandardRenderer,
    Transform,
} from "@dylanebert/shallot";
import {
    DiagnosticsOverlayPlugin,
    internText,
    Justify,
    registerDebugChord,
    Text,
    TextPlugin,
} from "@dylanebert/shallot/extras";
import { InterpolationTarget } from "@dylanebert/shallot/multiplayer";
import { Anchor, RenderLayers, VisualCorrection } from "@dylanebert/shallot/rendering";
import { resetInterpolation } from "@dylanebert/shallot/transform";
import { ArenaReturn, SEAT_COLORS, startPosition, startView, Tint } from "./arena";
import { aimedCube, HeldCube } from "./cubes";
import { ClientControls, ClientSession, ConnectionSlot, scene } from "./network";
import {
    LocalControls,
    LocalPlayer,
    showTouchActions,
    TouchControls,
    UpdatePlayerControlSystem,
} from "./player";

import { network } from "./runtime";

const LocalPresentation = {
    create: () => ({
        hint: 0,
        hintSeat: -1,
        returns: new Map<number, number>(),
        resume: [] as number[],
    }),
};

export const AppPlugin: Plugin = {
    name: "MultiplayerApp",
    dependencies: [ClientControls, TextPlugin, DiagnosticsOverlayPlugin],
    recovery: "stateless",
    initialize(world) {
        const topology = network(world);
        if (new URLSearchParams(location.search).has("record")) {
            registerDebugChord(world, "KeyR", () => {
                const blob = new Blob([JSON.stringify(topology.recordings(world))], {
                    type: "application/json",
                });
                const url = URL.createObjectURL(blob);
                const link = document.createElement("a");
                link.href = url;
                link.download = "multiplayer-recording.json";
                link.click();
                setTimeout(() => URL.revokeObjectURL(url), 0);
            });
        }
        world.resource(LocalControls).enabled = true;
        world.onDispose(() => topology.dispose());
        const ambient = world.resource(GlobalAmbientLight);
        ambient.color = 0xd8e4ff;
        ambient.brightness = 380;
        const sun = world.create();
        world.add(sun, Transform, { rotation: lookAtRotation(0, 0, 0, 0.7, -3.5, -0.35) });
        world.add(sun, DirectionalLight, {
            color: 0xffe8cc,
            illuminance: 4800,
            maximumDistance: 50,
            depthBias: 0.0005,
            shadowNormalBias: 1.8,
        });
        world.storage(DirectionalLight).shadowMapsEnabled.set(sun, 1);
        const fill = world.create();
        world.add(fill, Transform, { rotation: lookAtRotation(0, 0, 0, -1, -3, 0.5) });
        world.add(fill, DirectionalLight, { color: 0xd8e4ff, illuminance: 2800 });
        const avatarMesh = world.resource(Meshes).add({ name: "Avatar", ...capsule(0.3, 1.2) });
        const { eye } = scene(world).players[0]!;
        world.add(eye, Camera, {
            fov: matchMedia("(pointer: coarse)").matches ? 108 : 70,
            clearColor: 0x191816,
        });
        world.add(eye, StandardRenderer);
        const players = scene(world).players.map(({ player }) => player);
        for (const player of players) world.add(player, RenderLayers, { mask: 0 });
        for (const eid of world.query([Tint])) {
            world.add(eid, MeshInstance, players.includes(eid) ? { mesh: avatarMesh } : undefined);
            world.add(
                eid,
                MeshMaterial,
                world
                    .resource(Materials)
                    .add(StandardMaterial({ baseColor: world.get(eid, Tint)!.color })),
            );
        }
        const hint = world.create();
        world.resource(LocalPresentation).hint = hint;
        world.add(hint, Transform);
        world.add(hint, Anchor, { offset: Anchor.CENTER });
        world.add(hint, Text, {
            content: internText(
                world,
                matchMedia("(pointer: coarse)").matches
                    ? "Left side  Move\nRight side  Look"
                    : "Left click  Grab / Throw\nRight click  Set down\nWASD  Move",
            ),
            fontSize: 0.16,
            maxWidth: 3.4,
            justify: Justify.Center,
            color: 0xeee9df,
        });
    },
    systems: [
        {
            name: "pump-server",
            group: "setup",
            first: true,
            update(world) {
                network(world).pump(world.time.realDeltaTime);
            },
        },
        {
            name: "cube-colors",
            group: "simulation",
            update(world) {
                const client = world.resource(ClientSession).client;
                if (!client || client.slot < 0) return;
                const { players, cubes } = scene(world);
                const player = players[client.slot]!.player;
                const view = world.get(player, LocalPlayer);
                const held = world.storage(HeldCube);
                const holding = cubes.some((cube) => held.seat.get(cube) === client.slot + 1);
                const touch = world.resource(TouchControls);
                if (touch.holding !== holding) {
                    touch.holding = holding;
                    showTouchActions(touch);
                }
                // The click that captures the mouse only focuses, so nothing lights until a press can grab.
                const ready =
                    touch.used || world.resource(Devices).pointer.lock.status === "locked";
                const aimed =
                    view && ready && !holding
                        ? aimedCube(world, player, view.viewYaw, view.viewPitch)
                        : undefined;
                const materials = world.resource(Materials);
                const handles = world.storage(MeshMaterial).material;
                for (const cube of cubes) {
                    const color =
                        SEAT_COLORS[held.lastSeat.get(cube) - 1] ?? world.get(cube, Tint)!.color;
                    const handle = handles.get(cube);
                    const glow = cube === aimed ? 0.7 : held.seat.get(cube) ? 0.15 : 0;
                    const material = materials.get(handle);
                    if (
                        material?.baseColor[0] !== Math.fround(color[0]) ||
                        material.emissive[0] !== Math.fround(color[0] * glow)
                    )
                        materials.update(handle, {
                            baseColor: color,
                            emissive: [color[0] * glow, color[1] * glow, color[2] * glow],
                        });
                }
            },
        },
        {
            name: "arena-returns-presentation",
            group: "simulation",
            before: [UpdatePlayerControlSystem],
            update(world) {
                const { returns, resume } = world.resource(LocalPresentation);
                const targets = world.storage(InterpolationTarget).enabled;
                for (const eid of resume) targets.set(eid, 1);
                resume.length = 0;
                const count = world.storage(ArenaReturn).count;
                for (const eid of world.query([ArenaReturn])) {
                    const current = count.get(eid);
                    if (current === (returns.get(eid) ?? 0)) continue;
                    returns.set(eid, current);
                    // Drop the old remote samples and any prediction correction on this frame.
                    if (world.has(eid, InterpolationTarget) && targets.get(eid)) {
                        targets.set(eid, 0);
                        resume.push(eid);
                    }
                    world.remove(eid, VisualCorrection);
                    resetInterpolation(world, eid);
                }
            },
        },
        {
            name: "local-view",
            group: "simulation",
            before: [UpdatePlayerControlSystem],
            update(world) {
                const client = world.resource(ClientSession).client;
                if (!client) return;
                const presentation = world.resource(LocalPresentation);
                const seat = Math.max(0, client.slot);
                if (presentation.hintSeat !== seat) {
                    const [x, z] = startPosition(seat);
                    const { yaw } = startView(seat);
                    const s = Math.sin(yaw / 2) * Math.SQRT1_2;
                    const c = Math.cos(yaw / 2) * Math.SQRT1_2;
                    const pose = world.storage(Transform);
                    pose.translation.set(
                        presentation.hint,
                        x - 2.65 * Math.sin(yaw),
                        0.505,
                        z - 2.65 * Math.cos(yaw),
                    );
                    pose.rotation.set(presentation.hint, -c, s, s, c);
                    presentation.hintSeat = seat;
                }
                if (client.slot < 0) return;
                const { player, eye } = scene(world).players[client.slot]!;
                // The seat can arrive in preFixed, after this frame's input pass.
                if (!world.has(player, LocalPlayer)) {
                    const { yaw, pitch } = startView(client.slot);
                    world.add(player, LocalPlayer, {
                        viewYaw: yaw,
                        viewPitch: pitch,
                        initialized: 1,
                    });
                }
                world.storage(LocalPlayer).camera.set(player, eye);
                let occupied = 0;
                const slots = world.storage(ConnectionSlot).slot;
                for (const connection of world.query([ConnectionSlot]))
                    occupied |= 1 << slots.get(connection);
                for (const [slot, avatar] of scene(world).players.entries()) {
                    const layers = world.storage(RenderLayers).mask;
                    const mask = slot !== client.slot && occupied & (1 << slot) ? 1 : 0;
                    if (layers.get(avatar.player) !== mask) layers.set(avatar.player, mask);
                    if (avatar.eye === eye) continue;
                    world.remove(avatar.eye, Camera);
                    world.remove(avatar.eye, StandardRenderer);
                }
                if (!world.has(eye, Camera)) {
                    world.add(eye, Camera, {
                        fov: matchMedia("(pointer: coarse)").matches ? 108 : 70,
                        clearColor: 0x191816,
                    });
                    world.add(eye, StandardRenderer);
                }
            },
        },
    ],
};
