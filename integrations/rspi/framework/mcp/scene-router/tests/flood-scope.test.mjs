import test from "node:test";
import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { intake } from "../intake.mjs";

test("refuse retired policies and service catalogs before preparing an attachment request", async t => {
  const root = await mkdtemp(join(tmpdir(), "scene-flood-scope-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const host = { router: root, source: root, python: process.execPath, deployment: join(root, "deployment.json") };
  const deployment = { python: host.python, config: join(root, "services.json") };
  await writeFile(host.deployment, JSON.stringify({ ...deployment, policy_by_profile: { new_flood: "old.json" } }));
  await assert.rejects(intake(host), /独立部署配置/u);

  await writeFile(host.deployment, JSON.stringify(deployment));
  for (const catalog of [
    { mcpServers: { sar_flood: {} } },
    { schema_version: "0.1", services: { sar_flood: {} } },
  ]) {
    await writeFile(deployment.config, JSON.stringify(catalog));
    await assert.rejects(intake(host), /未发布的洪水处理服务/u);
  }
});

test("resolve service catalogs from the pinned source and explain unavailable dual-date flood products", async t => {
  const root = await mkdtemp(join(tmpdir(), "scene-retired-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const host = { router: root, source: root, python: process.execPath, deployment: join(root, "host.json") };
  const bridge = join(root, "integrations", "rspi");
  await mkdir(bridge, {recursive:true});
  await writeFile(join(bridge, "attachments.mjs"), `
    export const pinUpload = async () => ({sha256:"123456789abc"});
    export const runSceneC = async () => ({public:{task_id:"T08", profile:"new_flood",
      status:"unavailable", reason_code:"approved_policy_required"}});
  `);
  await writeFile(host.deployment, JSON.stringify({python:host.python,config:"services.json"}));
  await writeFile(join(root, "services.json"), JSON.stringify({mcpServers:{}}));
  const result = await intake(host, root, {question:"分析双期雷达洪水",files:["a.tif","b.tif"]},
    {ui:{confirm:async () => true}});
  assert.equal(result.issue.reason_code, "profile_not_released");
});
