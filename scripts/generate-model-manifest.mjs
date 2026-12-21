import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsDir = path.join(root, "public", "models");
const manifestPath = path.join(modelsDir, "manifest.json");
const weightFiles = ["model-000.bin", "model-001.bin"];
const tokenizerFile = "tokenizer.json";

function sha256(data) {
  return createHash("sha256").update(data).digest("hex");
}

async function readModelFile(file) {
  const data = await readFile(path.join(modelsDir, file));
  return {
    data,
    asset: {
      url: `/models/${file}`,
      bytes: data.byteLength,
      sha256: sha256(data),
    },
  };
}

const weightFilesData = await Promise.all(weightFiles.map(readModelFile));
const tokenizerFileData = await readModelFile(tokenizerFile);
const parts = weightFilesData.map((entry) => entry.asset);
const weightsHash = createHash("sha256");

for (const entry of weightFilesData) {
  weightsHash.update(entry.data);
}

const weightsSha256 = weightsHash.digest("hex");
const version = sha256(
  [...parts, tokenizerFileData.asset]
    .map((asset) => `${asset.url}\n${asset.bytes}\n${asset.sha256}`)
    .join("\n"),
);
const manifest = {
  version,
  tokenizer: tokenizerFileData.asset,
  weights: {
    bytes: parts.reduce((total, part) => total + part.bytes, 0),
    sha256: weightsSha256,
    parts,
  },
};

await mkdir(modelsDir, { recursive: true });
await writeFile(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
console.log(`Model manifest ${manifest.version.slice(0, 12)} written.`);
