import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { execFileSync } from "node:child_process";
import {
    chmodSync,
    existsSync,
    mkdirSync,
    mkdtempSync,
    readFileSync,
    statSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { removeTestDirectory } from "../../scripts/test-directory";
import { extractTarGz } from "./prebuilt";

setDefaultTimeout(TIMEOUT.node);

let root: string;
beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "shallot tar "));
});
afterAll(() => removeTestDirectory(root));

// Git Bash puts GNU tar ahead of Windows' own.
const gitTar = "C:\\Program Files\\Git\\usr\\bin";
for (const first of process.platform === "win32" ? ["", gitTar] : [""])
    test(`the host's tar fills a directory from an archive inside it${first && ", Git's too"}`, () => {
        if (first) expect(existsSync(join(first, "tar.exe"))).toBe(true);
        const source = join(root, `source${first.length}`);
        const cache = join(root, `cache${first.length}`);
        for (const directory of [join(source, "cef"), cache])
            mkdirSync(directory, { recursive: true });
        writeFileSync(join(source, "shallot-native"), "shell");
        chmodSync(join(source, "shallot-native"), 0o755);
        writeFileSync(join(source, "cef/libcef.so"), "cef");
        const path = process.env.PATH;
        if (first) process.env.PATH = `${first}${delimiter}${path}`;
        try {
            execFileSync("tar", ["-czf", "a.tar.gz", "-C", `../source${first.length}`, "."], {
                cwd: cache,
            });
            extractTarGz(join(cache, "a.tar.gz"), cache);
        } finally {
            process.env.PATH = path;
        }
        expect(readFileSync(join(cache, "cef/libcef.so"), "utf8")).toBe("cef");
        if (process.platform !== "win32")
            expect(statSync(join(cache, "shallot-native")).mode & 0o111).toBe(0o111);
    });
