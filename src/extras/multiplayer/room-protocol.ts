/** GET /rooms identifies the Shallot room listing separately from game-defined HTTP routes. */
export const ROOMS_LIST_HEADER = "Shallot-Rooms";
export const ROOMS_LIST_VERSION = "1";

/** Quick join would need to create a room, but the host has no room slot left. */
export const SERVER_FULL_CLOSE_CODE = 4004;

/** A rooms game's onAuth explicitly refused admission. */
export const ROOM_AUTH_REFUSED_CLOSE_CODE = 4002;
