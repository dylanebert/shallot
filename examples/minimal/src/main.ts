import { runApp } from "@dylanebert/shallot";
import { Welcome } from "./welcome";

await runApp({ plugins: [Welcome] });
