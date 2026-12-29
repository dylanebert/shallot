import type { System, World } from "../../engine";

export const hostSystems: readonly System[] = [];

/** No host is available to request pointer lock under Bun. */
export function requestPointerLock(_world: World): void {}

/** No host is available to release pointer lock under Bun. */
export function releasePointerLock(_world: World): void {}
