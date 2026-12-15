import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("../scripts/check_review_build.js", import.meta.url));
function fixture(t) {
  const cwd = mkdtempSync(join(tmpdir(), "review-build-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  mkdirSync(join(cwd, "public"));
  mkdirSync(join(cwd, "dist-review", "assets"), { recursive: true });
  for (const file of ["public/evidence.json", "dist-review/evidence.json"]) {
    writeFileSync(join(cwd, file), "{}");
  }
  writeFileSync(join(cwd, "dist-review", "index.html"), "<html></html>");
  writeFileSync(join(cwd, "dist-review", "assets", "index-test.js"), "");
  writeFileSync(join(cwd, "dist-review", "assets", "index-test.css"), "");
  return cwd;
}
function check(cwd, ...args) {
  return spawnSync(process.execPath, [script, ...args], { cwd, encoding: "utf8" });
}
test("review build accepts only the expected static file layout", (t) => {
  assert.equal(check(fixture(t)).status, 0);
});
test("review source check blocks extra files even if Git ignores them", (t) => {
  const cwd = fixture(t);
  writeFileSync(join(cwd, "public", "synthetic.csv"), "synthetic");
  assert.equal(check(cwd, "--source").status, 1);
});
test("review build rejects extra output and changed evidence", (t) => {
  const cwd = fixture(t);
  writeFileSync(join(cwd, "dist-review", "local.db"), "synthetic");
  assert.equal(check(cwd).status, 1);
  rmSync(join(cwd, "dist-review", "local.db"));
  writeFileSync(join(cwd, "dist-review", "evidence.json"), '{"changed":true}');
  assert.equal(check(cwd).status, 1);
});

test("review build rejects unexpected assets", (t) => {
  const cwd = fixture(t);
  writeFileSync(join(cwd, "dist-review", "assets", "synthetic.csv"), "synthetic");
  assert.equal(check(cwd).status, 1);
});
