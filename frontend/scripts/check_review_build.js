// The review build must contain only the reviewed aggregate evidence and assets.
import { readFile, readdir } from "node:fs/promises";
import { join } from "node:path";

async function exactEntries(directory, expected) {
  const entries = await readdir(directory, { withFileTypes: true });
  if (
    entries.length !== Object.keys(expected).length ||
    entries.some((entry) => !Object.hasOwn(expected, entry.name) ||
      !(expected[entry.name] === "dir" ? entry.isDirectory() : entry.isFile()))
  ) {
    throw new Error(`Unexpected files, directories or links in ${directory}`);
  }
}

try {
  await exactEntries("public", { "evidence.json": "file" });
  if (process.argv[2] !== "--source") {
    await exactEntries("dist-review", {
      "index.html": "file", "evidence.json": "file", assets: "dir",
    });
    const assets = await readdir(join("dist-review", "assets"), { withFileTypes: true });
    if (
      assets.some((entry) => !entry.isFile() || !/^[\w-]+\.(js|css)$/.test(entry.name)) ||
      !assets.some((entry) => entry.name.endsWith(".js")) ||
      !assets.some((entry) => entry.name.endsWith(".css"))
    ) {
      throw new Error("Unexpected review asset files");
    }
    const source = await readFile(join("public", "evidence.json"));
    const built = await readFile(join("dist-review", "evidence.json"));
    if (!source.equals(built)) throw new Error("Review evidence differs from the source snapshot");
    console.log("REVIEW_BUILD_CHECK_PASS");
  }
} catch (error) {
  console.error("REVIEW_BUILD_CHECK_FAILED:", error.message);
  process.exitCode = 1;
}
