import type { Plugin } from "@dylanebert/shallot";
import { APP_PLUGINS } from "../../../examples/first-person/src/plugins";

export const AppPlugin: Plugin = { name: "FirstPersonApp", dependencies: APP_PLUGINS };
