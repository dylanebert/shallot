import { hostSystems } from "#input-host";
import type { Plugin } from "../../engine";
import { InputSystem, ResetFrameInputSystem } from "./devices";

export { releasePointerLock, requestPointerLock } from "#input-host";
export {
    type AudioContextState,
    type AudioDevice,
    blurCanvas,
    cancelTouch,
    Devices,
    focusCanvas,
    type Keys,
    type Pointer,
    type PointerButton,
    type PointerButtonEvent,
    type PointerLock,
    type PointerLockStatus,
    type PointerModifiers,
    type PointerMotion,
    type PointerWheel,
    pointerButtons,
    pointerLockChanged,
    pointerMove,
    pointerWheel,
    pressButton,
    pressKey,
    releaseButton,
    releaseKey,
    requirePointerLock,
    setInputEnabled,
    type Touch,
    type TouchEvent,
    type TouchPoint,
    touchPoint,
} from "./devices";

/** Owns device facts, their platform producer and the frame boundary. */
export const InputPlugin: Plugin = {
    name: "Input",
    systems: [InputSystem, ...hostSystems, ResetFrameInputSystem],
};
