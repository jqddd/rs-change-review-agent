// Server-side adapter for RSPi. Never spread a browser body into the trusted options.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { copyFile, lstat, mkdir, mkdtemp, open, realpath, rm } from "node:fs/promises";
import { dirname, extname, isAbsolute, join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const repo = fileURLToPath(new URL("../../", import.meta.url));
// Bind a response to the process and project that prepared it, even if the
// caller later mutates or serializes it. Never restore this from browser JSON.
const sessions = new WeakMap();
const productKinds = new Set(`
  mask_label mask_viz support overlay comparison statistics vectors transition_label semantic_before semantic_after
  valid_mask candidate_mask candidate_metadata candidate_masks valid_observations_before valid_observations_after
  landcover_before landcover_after crop_support_fraction built_support_fraction crop_support_count built_support_count
  crop_support_span_days built_support_span_days current_model seasonal_states water_classes permanent_water
  water_mask_before water_mask_after water_probability_before water_probability_after cloud_probability_before
  cloud_probability_after power_ratio_after_before raw_flood_candidate new_flood_candidate dnbr nbr_before nbr_after
  landslide_probability building_mask damage_class change_magnitude_db signed_change_db backscatter_change_db
  direction_label urban_change_probability cva_magnitude spectral_difference mad_variates chi_square unchanged_tail
  segments breakpoints trajectory native_segments point_changes
`.trim().split(/\s+/));

function requireThat(ok) {
  if (!ok) throw new Error("Scene C host binding or artifact verification failed");
}

async function fingerprint(path) {
  const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await handle.stat();
    requireThat(info.isFile() && info.size > 0 && info.nlink === 1);
    const hash = createHash("sha256");
    for await (const part of handle.createReadStream({ autoClose: false })) hash.update(part);
    const current = await lstat(path);
    requireThat(info.dev === current.dev && info.ino === current.ino && info.size === current.size
      && info.mtimeMs === current.mtimeMs && info.ctimeMs === current.ctimeMs && current.nlink === 1);
    return hash.digest("hex");
  } finally {
    await handle.close();
  }
}

// Call at upload authorization time. Persist this receipt per user, project and attachment ID.
export async function pinUpload(projectRoot, uploadedPath) {
  requireThat(isAbsolute(projectRoot) && typeof uploadedPath === "string"
    && /^inputs\/[^/\\:\x00-\x1f\x7f]+$/u.test(uploadedPath));
  const root = await realpath(projectRoot);
  const path = join(root, uploadedPath);
  requireThat(dirname(path) === join(root, "inputs") && await realpath(path) === path);
  return { path, sha256: await fingerprint(path) };
}

function outside(root, path) {
  const rel = relative(root, path);
  return isAbsolute(rel) || rel === ".." || rel.startsWith(".." + sep);
}

function invoke(python, envelope, mode, signal) {
  const bytes = Buffer.from(JSON.stringify(envelope));
  requireThat(bytes.length <= 2_000_000 && isAbsolute(python));
  const args = ["-B", "-m", "mcp_services.cross_scene.workflow"];
  if (mode) args.push(mode);
  const env = { PYTHONNOUSERSITE: "1", PYTHONIOENCODING: "utf-8", PYTHONDONTWRITEBYTECODE: "1" };
  for (const key of ["PATH", "HOME", "TEMP", "TMP", "TMPDIR", "SYSTEMROOT", "USERPROFILE", "LANG"]) {
    if (process.env[key]) env[key] = process.env[key];
  }
  return new Promise((resolve, reject) => {
    const child = spawn(python, args, { cwd: repo, env, windowsHide: true, signal });
    const buffers = [];
    const fail = () => reject(new Error("Scene C private workflow unavailable"));
    let total = 0;
    child.once("error", fail);
    child.stdin.on("error", fail);
    child.stdout.on("data", chunk => {
      total += chunk.length;
      if (total > 4_000_000) { child.kill(); fail(); }
      else buffers.push(chunk);
    });
    // Router diagnostics remain private. Do not forward Python stderr to clients.
    child.stderr.resume();
    child.once("close", code => {
      try {
        const result = JSON.parse(Buffer.concat(buffers).toString("utf8"));
        const status = result.public?.status;
        requireThat(typeof status === "string" && code === (["verified", "ready"].includes(status) ? 0 : 2));
        resolve(result);
      } catch { fail(); }
    });
    child.stdin.end(bytes);
  });
}

async function bindResult(root, workRoot, python, result) {
  const status = result.public.status;
  if (status !== "verified" && status !== "ready") return result;
  const prepared = structuredClone(result.private.prepared);
  const work = prepared.request_root;
  requireThat(await realpath(work) === work && dirname(work) === workRoot
    && dirname(dirname(prepared.mcp_config)) === work && await realpath(prepared.mcp_config) === prepared.mcp_config
    && await fingerprint(prepared.mcp_config) === prepared.mcp_sha256);
  sessions.set(result, { root, workRoot, python, prepared, status,
    deliveries: structuredClone(result.private.deliveries) });
  return result;
}

// request is the only user-facing argument. uploads is a fresh allowlist, never a project-wide scan.
export async function runSceneC({ projectRoot, python, deployment, uploads, request, prepareOnly = false, signal }) {
  requireThat(isAbsolute(projectRoot) && isAbsolute(deployment.work_root) && typeof prepareOnly === "boolean");
  const root = await realpath(projectRoot);
  const workRoot = await realpath(deployment.work_root);
  requireThat(outside(root, workRoot) && outside(workRoot, root));
  for (const [key, item] of Object.entries(uploads)) {
    requireThat(/^[A-Za-z0-9_-]{1,80}$/.test(key) && dirname(item.path) === join(root, "inputs")
      && await realpath(item.path) === item.path && /^[0-9a-f]{64}$/.test(item.sha256));
  }
  const result = await invoke(python, { request, uploads, deployment: { ...deployment, work_root: workRoot } },
    prepareOnly ? "--prepare-only" : null, signal);
  return bindResult(root, workRoot, python, result);
}

// Only pass structuredContent obtained directly from the MCP transport, after closing it.
export async function finishSceneC({ projectRoot, session, receipt, signal }) {
  const root = await realpath(projectRoot);
  const binding = sessions.get(session);
  requireThat(binding?.root === root && binding.status === "ready" && receipt && typeof receipt === "object");
  sessions.delete(session);
  const { prepared, workRoot, python } = binding;
  const result = await invoke(python, { prepared, receipt }, "--collect", signal);
  return bindResult(root, workRoot, python, result);
}

// Optional, after the host checks the caller's permission to receive each product.
// Only a trusted, verified result returned in this process is accepted as the source.
export async function publishProducts(projectRoot, result, permittedKinds) {
  const root = await realpath(projectRoot);
  const binding = sessions.get(result);
  requireThat(binding?.root === root && binding.status === "verified" && Array.isArray(binding.deliveries)
    && Array.isArray(permittedKinds) && permittedKinds.length > 0
    && permittedKinds.every(kind => productKinds.has(kind)
      && binding.deliveries.some(step => Object.hasOwn(step.files, kind))));
  const approved = new Set(permittedKinds);
  const source = dirname(binding.prepared.mcp_config);
  const outputs = join(root, "outputs");
  await mkdir(outputs, { recursive: true, mode: 0o700 });
  requireThat(await realpath(outputs) === outputs);
  const dir = await mkdtemp(join(outputs, "scene-c-"));
  const published = [];
  try {
    for (const [index, step] of binding.deliveries.entries()) {
      for (const [kind, item] of Object.entries(step.files)) {
        if (!approved.has(kind)) continue;
        const ext = extname(item.path).toLowerCase();
        requireThat(!outside(source, item.path)
          && [".png", ".tif", ".tiff", ".csv", ".npz", ".geojson", ".json"].includes(ext)
          && await realpath(item.path) === item.path && await realpath(dir) === dir
          && await fingerprint(item.path) === item.sha256);
        const path = join(dir, (index + 1) + "-" + kind + ext);
        await copyFile(item.path, path, constants.COPYFILE_EXCL);
        requireThat(await fingerprint(path) === item.sha256 && (await lstat(path)).size === item.size_bytes);
        published.push({ step: index + 1, kind, path: relative(root, path).split(sep).join("/") });
      }
    }
    requireThat(published.length > 0);
    return published;
  } catch (error) {
    if (await realpath(dir).catch(() => null) === dir) await rm(dir, { recursive: true, force: true });
    throw error;
  }
}
