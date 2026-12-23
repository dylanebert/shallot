import {
    Body,
    Character,
    CharacterPlugin,
    clamp,
    component,
    Devices,
    entity,
    f32,
    GroundState,
    InputPlugin,
    mountOverlay,
    type Plugin,
    type Resource,
    releasePointerLock,
    requirePointerLock,
    Shape,
    type System,
    Time,
    type TouchPoint,
    Transform,
    u8,
    u32,
    Viewports,
    vec2,
    type World,
} from "@dylanebert/shallot";
import { readRenderGlobalTransform } from "@dylanebert/shallot/rendering";
import { PlayerMotion } from "./motion";

const MAX_PITCH = Math.PI / 2 - 0.01;
// the look normalizes by this fixed reference height, never the live canvas size.
const LOOK_REFERENCE_HEIGHT = 1080;

/** First-person feel on a kinematic capsule Body with Character. Input is consumed on fixed ticks; the separate camera's Transform is authored during simulation using interpolated fixed placement. */
export const Player = component(
    "Player",
    {
        /**
         * Look yaw in radians around world Y. Set spawn facing here; each fixed tick copies PlayerInput.yaw.
         */
        yaw: f32,
        /**
         * Look pitch in radians. Set spawn tilt here; each fixed tick copies PlayerInput.pitch. Local look clamps it to ±90°.
         */
        pitch: f32,
        /** walk speed (m/s) the move input is scaled to */
        speed: f32,
        /** Acceleration coefficient in inverse seconds, multiplied by maximum speed. */
        acceleration: f32,
        /** Horizontal damping coefficient in inverse seconds. */
        friction: f32,
        /** Downward acceleration in meters per second squared. */
        gravity: f32,
        /** Launch speed relative to the ground in meters per second. */
        jumpSpeed: f32,
        /** Grace period after leaving walkable ground, in seconds. */
        coyoteTime: f32,
        /** Lifetime of a jump press before landing, in seconds. */
        jumpBuffer: f32,
        /** sprint multiplier applied while Shift is held */
        sprint: f32,
        /** Height the capsule floats above walkable ground, in meters. Player writes it to `Character.pogoRest` and turns on `Character.steepWalls`, so walking climbs a step only about as tall as the capsule's walkable rounding below `maxSlope`. */
        hover: f32,
        /** camera height above the capsule center (the eye offset) */
        eyeHeight: f32,
        /** camera pull-back from the eye: 0 = first-person, > 0 = third-person */
        distance: f32,
        /** The linked camera: an entity with a Transform. Without a valid link, Player writes no camera pose. */
        camera: entity,
    },
    {
        defaults: () => ({
            yaw: 0,
            pitch: 0,
            speed: 4.317,
            sprint: 1.3,
            acceleration: 20,
            friction: 16,
            gravity: 29.5,
            jumpSpeed: 8.85,
            coyoteTime: 0.1,
            jumpBuffer: 0.1,
            hover: 0.05,
            eyeHeight: 0.7,
            distance: 0,
            camera: 0,
        }),
    },
);

/** Pointer-lock reads are World-scoped. */
export type { PointerLockStatus } from "@dylanebert/shallot";

export const LocalControls = { create: () => ({ enabled: false, capturePress: false }) };
function setupLocalControls(world: World): void {
    if (!world.resource(LocalControls).enabled) return;
    if (typeof document !== "undefined") {
        const canvas = document.querySelector("canvas");
        const overlay = mountOverlay(canvas, world);
        // Device button edges are gated until lock; the gesture requesting lock is also an action.
        const capturePress = (event: PointerEvent) => {
            if (
                event.pointerType === "mouse" &&
                event.button === 0 &&
                world.resource(Devices).pointer.lock.status !== "locked"
            )
                world.resource(LocalControls).capturePress = true;
        };
        canvas?.addEventListener("pointerdown", capturePress, true);
        world.onDispose(() => canvas?.removeEventListener("pointerdown", capturePress, true));
        const stick = document.createElement("div");
        stick.dataset.touchStick = "";
        stick.style.cssText =
            "display:none;position:absolute;width:140px;height:140px;border:1px solid #2a2420;border-radius:50%;background:#141210cc;pointer-events:none;transform:translate(-50%,-50%)";
        const knob = document.createElement("div");
        knob.style.cssText =
            "position:absolute;left:50%;top:50%;width:48px;height:48px;border-radius:50%;background:#f0e6d680";
        stick.append(knob);
        overlay.append(stick);
        Object.assign(world.resource(TouchControls), {
            stick,
            knob,
            used: matchMedia("(pointer: coarse)").matches,
        });
        world.onDispose(() => stick.remove());
    }
    requirePointerLock(world, true);
    world.onDispose(() => {
        releasePointerLock(world);
    });
}

/** Per-tick actions for one player. Producers write this record; fixed gameplay reads it without sampling devices. */
export const PlayerInput = component(
    "PlayerInput",
    {
        /** held lateral (positive right) and forward (positive forward) axes in [-1, 1] */
        move: vec2,
        /** whether sprint is held */
        sprint: u8,
        /** absolute look yaw in radians */
        yaw: f32,
        /** absolute look pitch in radians */
        pitch: f32,
        /** cumulative number of jump presses produced for this player */
        jumpPresses: u32,
        /** Cumulative presses of the grab / set-down and throw actions. */
        grabPresses: u32,
        throwPresses: u32,
    },
    {
        defaults: () => ({
            move: [0, 0],
            sprint: 0,
            yaw: 0,
            pitch: 0,
            jumpPresses: 0,
            grabPresses: 0,
            throwPresses: 0,
        }),
    },
);

/** Local device ownership and the camera angles accumulated before each fixed loop. */
export const LocalPlayer = component(
    "LocalPlayer",
    {
        /** tab-local camera link; never sent by authority */
        camera: entity,
        move: vec2,
        sprint: u8,
        jumpPresses: u32,
        grabPresses: u32,
        throwPresses: u32,
        /** look radians per mouse CSS pixel at the fixed 1080px reference height */
        sensitivity: f32,
        /** touch look degrees per CSS pixel of drag */
        touchSensitivity: f32,
        /** locally accumulated view yaw in radians */
        viewYaw: f32,
        /** locally accumulated view pitch in radians */
        viewPitch: f32,
        /** whether the view angles have been seeded from Player */
        initialized: u8,
    },
    {
        presentation: true,
        defaults: () => ({
            camera: 0,
            move: [0, 0],
            sprint: 0,
            jumpPresses: 0,
            grabPresses: 0,
            throwPresses: 0,
            sensitivity: 1.5,
            touchSensitivity: 0.35,
            viewYaw: 0,
            viewPitch: 0,
            initialized: 0,
        }),
    },
);

const LOCAL_PLAYERS = [LocalPlayer, Player];

export const TouchControls: Resource<{
    used: boolean;
    buttons: HTMLButtonElement[];
    holding: boolean;
    presses: Set<"grab" | "throw">;
    grab?: HTMLButtonElement;
    throw?: HTMLButtonElement;
    stick?: HTMLDivElement;
    knob?: HTMLDivElement;
}> = { create: () => ({ used: false, buttons: [], holding: false, presses: new Set() }) };

/** Mount an action on the example overlay; touch reveals it and queues a local action. */
export function mountTouchButton(
    parent: HTMLElement,
    world: World,
    label: string,
    action: "grab" | "throw",
): HTMLButtonElement {
    const controls = world.resource(TouchControls);
    const button = document.createElement("button");
    button.tabIndex = -1;
    button.onfocus = () => button.blur();
    button.textContent = label;
    button.dataset.touchAction = action;
    button.style.cssText = `display:none;position:absolute;right:calc(24px + env(safe-area-inset-right));bottom:calc(${action === "grab" ? 32 : 104}px + env(safe-area-inset-bottom));width:64px;height:64px;border-radius:50%;pointer-events:auto;touch-action:none`;
    button.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        controls.presses.add(action);
    });
    controls.buttons.push(button);
    parent.append(button);
    world.onDispose(() => button.remove());
    return button;
}

export function showTouchActions(controls: ReturnType<typeof TouchControls.create>) {
    for (const button of controls.buttons) {
        const display =
            controls.used && (button !== controls.throw || controls.holding) ? "" : "none";
        if (button.style.display !== display) button.style.display = display;
    }
    const label = controls.holding ? "Set down" : "Grab";
    if (controls.grab && controls.grab.textContent !== label) controls.grab.textContent = label;
}

/** Sample the local devices once per frame, before any fixed ticks. */
export const LocalPlayerInputSystem: System = {
    name: "local-input",
    group: "setup",
    update(world) {
        const devices = world.resource(Devices);
        const active = devices.enabled;
        const controls = world.resource(TouchControls);
        const capture = world.resource(LocalControls);
        const width = world.resource(Viewports).get(devices.focused)?.cssWidth ?? 0;
        let stick: TouchPoint | undefined;
        let look: TouchPoint | undefined;
        for (const point of devices.touch.held.values()) {
            if (point.startX < width / 2) stick ??= point;
            else look ??= point;
        }
        let stickX = 0;
        let stickY = 0;
        if (stick && active) {
            const x = stick.x - stick.startX;
            const y = stick.y - stick.startY;
            const magnitude = Math.hypot(x, y);
            if (magnitude > 7) {
                const scale = Math.min(1, magnitude / 70) / magnitude;
                stickX = x * scale;
                stickY = -y * scale;
            }
        }
        if (devices.touch.pressed.size || globalThis.matchMedia?.("(pointer: coarse)").matches)
            controls.used = true;
        showTouchActions(controls);
        if (controls.stick && controls.knob) {
            controls.stick.style.display = stick && active ? "" : "none";
            if (stick) {
                controls.stick.style.left = `${stick.startX}px`;
                controls.stick.style.top = `${stick.startY}px`;
                controls.knob.style.transform = `translate(calc(-50% + ${stickX * 70}px), calc(-50% - ${stickY * 70}px))`;
            }
        }
        const players = world.storage(Player);
        const local = world.storage(LocalPlayer);
        const inputs = local;
        for (const eid of world.query(LOCAL_PLAYERS)) {
            if (!local.initialized.get(eid)) {
                local.viewYaw.set(eid, players.yaw.get(eid));
                local.viewPitch.set(eid, players.pitch.get(eid));
                local.initialized.set(eid, 1);
            }

            let yaw = local.viewYaw.get(eid);
            let pitch = local.viewPitch.get(eid);
            if (
                active &&
                devices.touch.held.size === 0 &&
                devices.pointer.lock.status === "locked"
            ) {
                const sensitivity = local.sensitivity.get(eid) / LOOK_REFERENCE_HEIGHT;
                yaw -= devices.pointer.deltaX * sensitivity;
                pitch = clamp(pitch - devices.pointer.deltaY * sensitivity, -MAX_PITCH, MAX_PITCH);
                local.viewYaw.set(eid, yaw);
                local.viewPitch.set(eid, pitch);
            }

            if (active && look) {
                const sensitivity = (local.touchSensitivity.get(eid) * Math.PI) / 180;
                yaw -= look.deltaX * sensitivity;
                pitch = clamp(pitch - look.deltaY * sensitivity, -MAX_PITCH, MAX_PITCH);
                local.viewYaw.set(eid, yaw);
                local.viewPitch.set(eid, pitch);
            }

            const move = inputs.move.column;
            const offset = eid * 2;
            move[offset] = active
                ? Number(devices.keys.held.has("KeyD")) - Number(devices.keys.held.has("KeyA"))
                : 0;
            move[offset + 1] = active
                ? Number(devices.keys.held.has("KeyW")) - Number(devices.keys.held.has("KeyS"))
                : 0;
            move[offset] = clamp(move[offset] + stickX, -1, 1);
            move[offset + 1] = clamp(move[offset + 1] + stickY, -1, 1);
            inputs.move.markChanged(eid);
            inputs.sprint.set(
                eid,
                Number(
                    active &&
                        (devices.keys.held.has("ShiftLeft") || devices.keys.held.has("ShiftRight")),
                ),
            );
            local.viewYaw.set(eid, yaw);
            local.viewPitch.set(eid, pitch);
            if (active && !world.time.paused && devices.keys.pressed.has("Space")) {
                inputs.jumpPresses.set(eid, inputs.jumpPresses.get(eid) + 1);
            }
            if (active && !world.time.paused) {
                const buttons =
                    devices.pointer.lock.status === "locked" && devices.touch.held.size === 0
                        ? devices.pointer.buttonEvents
                        : [];
                const left =
                    capture.capturePress ||
                    buttons.some((event) => event.button === "left" && event.pressed);
                const right = buttons.some((event) => event.button === "right" && event.pressed);
                if (
                    controls.presses.has("grab") ||
                    (right && controls.holding) ||
                    (left && !controls.holding)
                )
                    inputs.grabPresses.set(eid, inputs.grabPresses.get(eid) + 1);
                if (controls.presses.has("throw") || (left && controls.holding))
                    inputs.throwPresses.set(eid, inputs.throwPresses.get(eid) + 1);
            }
        }
        capture.capturePress = false;
        controls.presses.clear();
    },
};

/** Fixed-tick input and feel, before the published character movement systems. */
export const DrivePlayerSystem: System = {
    name: "drive",
    group: "fixed",
    before: CharacterPlugin.systems,
    update(world) {
        const players = world.storage(Player);
        const characters = world.storage(Character);
        const motion = world.storage(PlayerMotion);
        const inputs = world.storage(PlayerInput);
        const shapes = world.storage(Shape);
        const dt = Time.FIXED_DT;
        for (const eid of world.query(DRIVEN_PLAYERS)) {
            if (!world.has(eid, PlayerMotion)) world.add(eid, PlayerMotion);
            if (!world.has(eid, PlayerInput)) {
                world.add(eid, PlayerInput, {
                    yaw: players.yaw.get(eid),
                    pitch: players.pitch.get(eid),
                });
            }
            const pogoRest = 1 + players.hover.column[eid] / shapes.radius.column[eid];
            if (characters.pogoRest.column[eid] !== Math.fround(pogoRest))
                characters.pogoRest.set(eid, pogoRest);
            if (characters.steepWalls.column[eid] !== 1) characters.steepWalls.set(eid, 1);
            const grounded = characters.groundState.column[eid] === GroundState.OnGround;
            let coyote = grounded
                ? players.coyoteTime.column[eid]
                : Math.max(0, motion.coyote.column[eid] - dt);
            let buffer = Math.max(0, motion.buffer.column[eid] - dt);
            const jumpPresses = inputs.jumpPresses.column[eid];
            if (jumpPresses !== motion.lastJumpPresses.column[eid]) {
                buffer = players.jumpBuffer.column[eid];
            }
            motion.lastJumpPresses.set(eid, jumpPresses);
            const yaw = inputs.yaw.column[eid];
            players.yaw.set(eid, yaw);
            players.pitch.set(eid, inputs.pitch.column[eid]);
            let vx = characters.velocity.column[eid * 4] - motion.carry.column[eid * 4];
            let vy = characters.velocity.column[eid * 4 + 1] - motion.carry.column[eid * 4 + 1];
            let vz = characters.velocity.column[eid * 4 + 2] - motion.carry.column[eid * 4 + 2];
            const speed = Math.sqrt(vx * vx + vy * vy + vz * vz);
            if (speed < 0.01) {
                vx = 0;
                vz = 0;
            } else {
                const ratio =
                    Math.max(0, speed - Math.max(1, speed) * players.friction.column[eid] * dt) /
                    speed;
                vx *= ratio;
                vz *= ratio;
            }
            if (grounded) vy = 0;
            const inputOffset = eid * 2;
            const lx = inputs.move.column[inputOffset];
            const forward = inputs.move.column[inputOffset + 1];
            const length = Math.sqrt(lx * lx + forward * forward);
            const maxSpeed =
                players.speed.column[eid] *
                (grounded && inputs.sprint.column[eid] !== 0 ? players.sprint.column[eid] : 1);
            if (length > 0) {
                const dx = (-forward * Math.sin(yaw) + lx * Math.cos(yaw)) / length;
                const dz = (-forward * Math.cos(yaw) - lx * Math.sin(yaw)) / length;
                const acceleration = Math.min(
                    Math.max(0, maxSpeed - vx * dx - vz * dz),
                    players.acceleration.column[eid] * maxSpeed * dt,
                );
                vx += acceleration * dx;
                vz += acceleration * dz;
            }
            if (buffer > 0 && (grounded || coyote > 0)) {
                vy = players.jumpSpeed.column[eid];
                coyote = 0;
                buffer = 0;
            }
            vy -= players.gravity.column[eid] * dt;
            const gx = grounded ? characters.groundVelocity.column[eid * 4] : 0;
            const gy = grounded ? characters.groundVelocity.column[eid * 4 + 1] : 0;
            const gz = grounded ? characters.groundVelocity.column[eid * 4 + 2] : 0;
            const offset = eid * 4;
            const velocity = characters.velocity.column;
            velocity[offset] = vx + gx;
            velocity[offset + 1] = vy + gy;
            velocity[offset + 2] = vz + gz;
            velocity[offset + 3] = 0;
            characters.velocity.markChanged(eid);
            const carry = motion.carry.column;
            carry[offset] = gx;
            carry[offset + 1] = gy;
            carry[offset + 2] = gz;
            motion.carry.markChanged(eid);
            motion.coyote.column[eid] = coyote;
            motion.coyote.markChanged(eid);
            motion.buffer.column[eid] = buffer;
            motion.buffer.markChanged(eid);
        }
    },
};
// query terms held once, so a steady frame mints no array.
const PLAYER_BODIES = [Player, Body];
const DRIVEN_PLAYERS = [Player, Body, Character];

// Follow the same blended, correction-smoothed placement the renderer draws.
const renderPose = new Float32Array(12);
function followPos(world: World, eid: number, out: [number, number, number]): void {
    readRenderGlobalTransform(world, eid, renderPose);
    out[0] = renderPose[0]!;
    out[1] = renderPose[1]!;
    out[2] = renderPose[2]!;
}

function findCamera(world: World, eid: number): number {
    const cam =
        (world.has(eid, LocalPlayer) ? world.storage(LocalPlayer).camera.get(eid) : 0) ||
        world.storage(Player).camera.get(eid);
    if (!cam || !world.has(cam, Transform)) return -1;
    return cam;
}

// FPS orientation from yaw (around world Y) then pitch (around the camera's right axis). Matches the
// forward used for the move basis + the third-person offset (forward = q·(0,0,−1)).
function setLook(world: World, cam: number, yaw: number, pitch: number): void {
    const hy = yaw * 0.5;
    const hp = pitch * 0.5;
    const sy = Math.sin(hy);
    const cy = Math.cos(hy);
    const sp = Math.sin(hp);
    const cp = Math.cos(hp);
    const rotation = world.storage(Transform).rotation;
    const offset = cam * 4;
    rotation.column[offset] = cy * sp;
    rotation.column[offset + 1] = sy * cp;
    rotation.column[offset + 2] = -sy * sp;
    rotation.column[offset + 3] = cy * cp;
    rotation.markChanged(cam);
}

const _pos: [number, number, number] = [0, 0, 0];

/** Follow the avatar's blended placement, including its presentation-only correction. */
export const UpdatePlayerControlSystem: System = {
    name: "control",
    group: "simulation",

    setup: setupLocalControls,

    update(world: World) {
        const players = world.storage(Player);
        const local = world.storage(LocalPlayer);
        for (const eid of world.query(PLAYER_BODIES)) {
            const yaw = world.has(eid, LocalPlayer)
                ? local.viewYaw.column[eid]
                : players.yaw.column[eid];
            const pitch = world.has(eid, LocalPlayer)
                ? local.viewPitch.column[eid]
                : players.pitch.column[eid];
            const sy = Math.sin(yaw);
            const cy = Math.cos(yaw);

            const cam = findCamera(world, eid);
            if (cam < 0) continue;

            // pivot = the eye; the camera sits `distance` back along the look forward (0 = first-person).
            followPos(world, eid, _pos);
            const cp = Math.cos(pitch);
            const fx = -cp * sy;
            const fy = Math.sin(pitch);
            const fz = -cp * cy;
            const dist = world.storage(Player).distance.column[eid];
            const eyeY = _pos[1] + world.storage(Player).eyeHeight.column[eid];
            world
                .storage(Transform)
                .translation.set(cam, _pos[0] - fx * dist, eyeY - fy * dist, _pos[2] - fz * dist);
            setLook(world, cam, yaw, pitch);
        }
    },
};

/** First-person feel and camera over standard physics's velocity-driven capsule. */
export const PlayerPlugin: Plugin = {
    name: "Player",
    // Fixed movement lives in components; Devices belongs to Input.
    recovery: "stateless",
    systems: [DrivePlayerSystem, UpdatePlayerControlSystem, LocalPlayerInputSystem],
    components: [PlayerMotion, Player, PlayerInput, LocalPlayer],
    dependencies: [CharacterPlugin, InputPlugin],
};
