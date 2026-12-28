// RSPi stdio client for the sealed public batches, with a second pin for Mac resource management.
import {dirname,join} from "node:path";
import {realpathSync,readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
const here=import.meta.dirname,dir=dirname(here),root=dirname(dir);
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const [batch,experiment,group]=process.argv.slice(2);
const grants={paired:["joinedbase","joinedrule","guideonly","memoryonly"],deepseek:["dsmix","dsbase"],confirmation:["nextmix"],release:["geoall","georule"]};
assert.ok(/^[a-f0-9]{16}$/.test(batch)&&Object.hasOwn(grants,group)&&grants[group].includes(experiment));
const pkg=realpathSync(join(root,"RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/package.json"));
const sdk=realpathSync(join(dirname(pkg),"../pi-mcp/dist/index.js"));
const {McpClient,StdioTransport}=await import(pathToFileURL(sdk).href);
const registry=json(join(root,"workbench/agent/mcp.json")).mcpServers.rs_tasks;
assert.deepEqual(registry,json(join(dir,"release/endpoint.json")));
const releasePath=join(dir,group,group==="release"?"workbench.json":"release.json");
const release=json(releasePath),sum=hash(releasePath),resources=hash(join(here,"release.json"));
const profile=json(join(here,"release.json"));
assert.ok(!profile.preflight && profile.files[releasePath]===sum);
for(const [p,v] of Object.entries(profile.files))assert.equal(hash(p),v);
assert.equal(registry.args.at(-1),group==="release"?sum:release.base);
assert.equal(registry.cwd,join(root,"source"));
assert.ok(Object.hasOwn(release.monitoring,experiment));
const args=["-I","-B","-u",join(here,"bounded.py"),"--group",group,"--batch",batch,"--mode",experiment,"--resources",resources,"--sha256",sum];
const client=new McpClient({name:"rs-monitor-rspi",version:"1.0",requestTimeoutMs:43200000});
const t=new StdioTransport({command:registry.command,args,cwd:registry.cwd,env:{...registry.env,
    PATH:"/usr/bin:/bin:/usr/sbin:/sbin",HOME:join(root,"workbench/home"),PI_OFFLINE:"1",LANG:"en_US.UTF-8"},
    inheritEnv:false,stderr:"pipe",onStderr:v=>{if(!v.includes("Processing request of type"))process.stderr.write(v)}});
let receipt,server;
try{
 const init=await client.connect(t),tools=(await client.listTools()).map(v=>v.name);
 server=init.serverInfo.name;
 assert.equal(server,"rs_cross_scene_workbench");
 assert.ok(tools.includes("run_monitoring_panel"));
 console.log("RSPi",server,experiment,batch);
 console.log("Mac bounded profile",resources,"study",sum);
 const result=await client.callTool("run_monitoring_panel",{batch,experiment});
 if(result.isError)throw Error(JSON.stringify(result.content).slice(0,820));
 receipt=result.structuredContent??JSON.parse(result.content[0].text);
 assert.equal(receipt.name,experiment);assert.equal(receipt.batch,batch);
 assert.equal(receipt.seal,release.monitoring[experiment]);
 assert.equal(receipt.sha256,hash(join(dir,"panels",batch,"closed.json")));
}finally{await client.close()}
const folder=join(dir,"panels",batch);
const evidence=join(here,"evidence",batch+".jsonl");
const events=readFileSync(evidence,"utf8").trim().split("\n").map(JSON.parse);
assert.ok(events[0].start===experiment && events.every(s=>!s.stop));
writeFileSync(join(folder,"transport.json"),JSON.stringify({batch,experiment,server,tool:"run_monitoring_panel",
    release:sum,resources,entry:"rs-bounded",receipt},null,2)+"\n",{flag:"wx"});
console.log(JSON.stringify(receipt));
