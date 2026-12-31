import { setDefaultTimeout, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { removeTestDirectory } from "../../scripts/test-directory";
import { assertShipped } from "./create.fixture";

setDefaultTimeout(TIMEOUT.node);

test("physics's project derives its manifest and workflow from the template and owns the standard favicon", () => {
    const scratch = mkdtempSync(join(tmpdir(), "shallot-create-"));
    try {
        assertShipped("physics", join(scratch, "game"));
    } finally {
        removeTestDirectory(scratch);
    }
});
