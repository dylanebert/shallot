import { afterAll, beforeAll, beforeEach, expect, setDefaultTimeout, test } from "bun:test";
import {
    chmodSync,
    mkdirSync,
    mkdtempSync,
    readFileSync,
    realpathSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, delimiter, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "./bun-child";
import { packCheckout } from "./pack-checkout";
import { packedInstall } from "./packed-install-spawn";
import { removeTestDirectory } from "./test-directory";

setDefaultTimeout(TIMEOUT.node);

const root = realpathSync.native(mkdtempSync(resolve(tmpdir(), "shallot-icons-packed-")));
const installer = resolve(root, "cli");
const project = resolve(root, "game");
const env = { ...process.env };
let projectCli: string;
let standardSvg: Buffer<ArrayBuffer>;
let standardPng: Buffer<ArrayBuffer>;
let standardHtml: string;
const target =
    process.platform === "darwin" ? "mac" : process.platform === "win32" ? "windows" : "linux";
const buildArgs = ["build", "--target", target, "--portable", "--base", "/nested/"];
const out = resolve(
    project,
    `build/${target}/debug-portable`,
    ...(target === "mac" ? ["game.app/Contents/Resources"] : []),
);
const run = (args: string[], cwd = project) => {
    const result = Bun.spawnSync({
        ...bunChild(args),
        cwd,
        env,
        stdout: "pipe",
        stderr: "pipe",
    });
    expect(result.exitCode, result.stderr.toString()).toBe(0);
    return result.stdout.toString();
};

beforeAll(() => {
    const archive = packCheckout(["--quiet", "--destination", root]);
    const spec = `file:../${basename(archive)}`;
    mkdirSync(installer);
    writeFileSync(
        resolve(installer, "package.json"),
        JSON.stringify({
            name: "packed-icon-cli",
            private: true,
            dependencies: { "@dylanebert/shallot": spec },
        }),
    );
    packedInstall(["install", "--linker=isolated", "--no-progress"], installer, "icon CLI install");
    const installed = resolve(installer, "node_modules/@dylanebert/shallot");
    const manifest = JSON.parse(readFileSync(resolve(installed, "package.json"), "utf8"));
    const cli = resolve(installed, manifest.bin.shallot);
    run([cli, "create", project], installer);
    const pkgPath = resolve(project, "package.json");
    const pkg = JSON.parse(readFileSync(pkgPath, "utf8"));
    pkg.dependencies["@dylanebert/shallot"] = spec;
    writeFileSync(pkgPath, JSON.stringify(pkg));
    packedInstall(
        ["install", "--linker=isolated", "--no-progress"],
        project,
        "icon consumer install",
    );
    projectCli = resolve(project, "node_modules/@dylanebert/shallot", manifest.bin.shallot);
    const tools = resolve(root, "tools");
    const runtime = resolve(root, "cef");
    mkdirSync(tools);
    mkdirSync(runtime);
    if (target === "mac") mkdirSync(resolve(runtime, "Chromium Embedded Framework.framework"));
    else
        writeFileSync(
            resolve(runtime, target === "windows" ? "libcef.dll" : "libcef.so"),
            "fixture CEF library, never launched",
        );
    const cargoSource = `const fs=require('node:fs'),path=require('node:path');
const args=process.argv.slice(2),target=args[args.indexOf('--target')+1];
const out=path.join(process.env.CARGO_TARGET_DIR,target,'debug');fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(path.join(out,'shallot-native'+(target.includes('windows')?'.exe':'')),'fixture shell, never launched');
fs.writeFileSync(path.join(out,'shallot-helper'),'fixture helper, never launched');
console.log(JSON.stringify({reason:'build-script-executed',package_id:'path+file:///fixture#shallot-native@0.10.0',env:[['SHALLOT_CEF_DIR',process.env.FIXTURE_RUNTIME]]}));`;
    if (process.platform === "win32") {
        writeFileSync(resolve(tools, "cargo.js"), cargoSource);
        writeFileSync(
            resolve(tools, "cargo.cmd"),
            `@echo off\r\n"${process.execPath}" "%~dp0cargo.js" %*\r\n`,
        );
    } else {
        writeFileSync(resolve(tools, "cargo"), `#!${process.execPath}\n${cargoSource}`);
        chmodSync(resolve(tools, "cargo"), 0o755);
    }
    if (process.platform === "darwin") {
        // The fixture shell is not Mach-O; signing is outside this asset-packaging claim.
        writeFileSync(resolve(tools, "codesign"), "#!/bin/sh\nexit 0\n");
        chmodSync(resolve(tools, "codesign"), 0o755);
    }
    env.PATH = `${tools}${delimiter}${env.PATH}`;
    env.FIXTURE_RUNTIME = runtime;
    env.CEF_PATH = undefined;
    env.WSL_INTEROP = undefined;
    standardSvg = readFileSync(resolve(installed, "examples/minimal/public/icon.svg"));
    standardPng = readFileSync(resolve(installed, "assets/icon-1024.png"));
    standardHtml = readFileSync(resolve(project, "index.html"), "utf8");
}, TIMEOUT.startup);

afterAll(() => removeTestDirectory(root));

beforeEach(() => {
    writeFileSync(resolve(project, "public/icon.svg"), standardSvg);
    rmSync(resolve(project, "public/icon.png"), { force: true });
    writeFileSync(resolve(project, "index.html"), standardHtml);
});

test("installed packed CLI builds the default favicon and native PNG at a nested web base", () => {
    expect(readFileSync(resolve(project, "public/icon.svg"))).toEqual(standardSvg);
    run([projectCli, ...buildArgs]);
    expect(readFileSync(resolve(project, "dist/index.html"), "utf8")).toContain(
        'href="/nested/icon.svg"',
    );
    expect(readFileSync(resolve(out, "dist/icon.svg"))).toEqual(standardSvg);
    expect(readFileSync(resolve(out, "dist/icon.png"))).toEqual(standardPng);
});

test("installed packed CLI preserves editable favicon and native PNG at a nested web base", () => {
    const customSvg = Buffer.from(
        '<svg xmlns="http://www.w3.org/2000/svg"><circle r="4" fill="red"/></svg>',
    );
    const customPng = Buffer.from(standardPng);
    // The trailing ancillary bytes distinguish consumer ownership without changing the PNG image.
    const customBytes = Buffer.concat([customPng, Buffer.from("consumer PNG")]);
    writeFileSync(resolve(project, "public/icon.svg"), customSvg);
    writeFileSync(resolve(project, "public/icon.png"), customBytes);
    run([projectCli, ...buildArgs]);
    expect(readFileSync(resolve(out, "dist/icon.svg"))).toEqual(customSvg);
    expect(readFileSync(resolve(out, "dist/icon.png"))).toEqual(customBytes);
    expect(readFileSync(resolve(project, "dist/index.html"), "utf8")).toContain(
        'href="/nested/icon.svg"',
    );
});

test("installed packed web build does not inject a favicon the consumer removed", () => {
    const htmlPath = resolve(project, "index.html");
    writeFileSync(htmlPath, readFileSync(htmlPath, "utf8").replace(/<link rel="icon"[^>]+>/, ""));
    run(["run", "build", "--base", "/nested/"]);
    expect(readFileSync(resolve(project, "dist/index.html"), "utf8")).not.toContain('rel="icon"');
});
