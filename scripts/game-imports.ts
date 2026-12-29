import * as root from "@dylanebert/shallot";
import * as app from "@dylanebert/shallot/app";
import * as audio from "@dylanebert/shallot/audio";
import * as bloom from "@dylanebert/shallot/bloom";
import * as ecs from "@dylanebert/shallot/ecs";
import * as effectStack from "@dylanebert/shallot/effect-stack";
import * as extras from "@dylanebert/shallot/extras";
import * as gltf from "@dylanebert/shallot/gltf";
import * as input from "@dylanebert/shallot/input";
import * as mesh from "@dylanebert/shallot/mesh";
import * as multiplayer from "@dylanebert/shallot/multiplayer";
import * as multiplayerBun from "@dylanebert/shallot/multiplayer/bun";
import * as multiplayerTesting from "@dylanebert/shallot/multiplayer/testing";
import * as physics from "@dylanebert/shallot/physics";
import * as rendering from "@dylanebert/shallot/rendering";
import * as runtime from "@dylanebert/shallot/runtime";
import * as standardAudio from "@dylanebert/shallot/standard/audio";
import * as standardPhysics from "@dylanebert/shallot/standard/physics";
import * as standardRendering from "@dylanebert/shallot/standard/rendering";
import * as transform from "@dylanebert/shallot/transform";
import * as utils from "@dylanebert/shallot/utils";
import * as webgpu from "@dylanebert/shallot/webgpu";
import type manifest from "../package.json";

// Tooling and the opt-in browser API are not game entry points.
type GameSubpath = Exclude<
    keyof typeof manifest.exports,
    "./dom" | "./tsconfig.json" | "./bun" | "./vite" | "./testing" | "./testing/gpu"
>;

export const gameImports = {
    ".": root,
    "./extras": extras,
    "./runtime": runtime,
    "./webgpu": webgpu,
    "./ecs": ecs,
    "./utils": utils,
    "./app": app,
    "./input": input,
    "./audio": audio,
    "./standard/audio": standardAudio,
    "./mesh": mesh,
    "./rendering": rendering,
    "./standard/rendering": standardRendering,
    "./multiplayer": multiplayer,
    "./multiplayer/bun": multiplayerBun,
    "./multiplayer/testing": multiplayerTesting,
    "./bloom": bloom,
    "./gltf": gltf,
    "./effect-stack": effectStack,
    "./physics": physics,
    "./transform": transform,
    "./standard/physics": standardPhysics,
} satisfies Record<GameSubpath, object>;
