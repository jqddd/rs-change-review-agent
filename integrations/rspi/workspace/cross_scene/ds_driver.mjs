// Launch mixed monitoring jobs using the same deferred RSPi server as /rs-deepseek.
import {dirname,join} from "node:path";
import {realpathSync,readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
const dir=import.meta.dirname,root=dirname(dir),json=path=>JSON.parse(readFileSync(path,"utf8"));
const pkg=realpathSync(join(root,"RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/package.json"));
const sdk=realpathSync(join(dirname(pkg),"../pi-mcp/dist/index.js"));
const {McpClient,StdioTransport}=await import(pathToFileURL(sdk).href);
const registry=json(join(root,"workbench/agent/mcp.json")).mcpServers.rs_tasks;
assert.deepEqual(registry,json(join(dir,"release/endpoint.json")));
const releasePath=join(dir,"deepseek/release.json");
const release=json(releasePath);
assert.equal(registry.args.at(-1),release.base);
const sum=createHash("sha256").update(readFileSync(releasePath)).digest("hex");
const server={...registry,args:["-B","-m","mcp_services.cross_scene.deepseek_panel","--sha256",sum]};
assert.equal(server.cwd,join(root,"source"));
assert.equal(server.args[2],"mcp_services.cross_scene.deepseek_panel");
const [batch,experiment]=process.argv.slice(2);
assert.ok(/^[a-f0-9]{16}$/.test(batch)&&Object.hasOwn(release.monitoring,experiment));
const client=new McpClient({name:"rs-monitor-rspi",version:"1.0",requestTimeoutMs:43200000});
const t=new StdioTransport({command:server.command,args:server.args,cwd:server.cwd,env:{...server.env,
    PATH:"/usr/bin:/bin:/usr/sbin:/sbin",HOME:join(root,"workbench/home"),PI_OFFLINE:"1",LANG:"en_US.UTF-8"},
    inheritEnv:false,stderr:"pipe",onStderr:v=>{if(!v.includes("Processing request of type"))process.stderr.write(v)}});
try {
 const init=await client.connect(t),tools=(await client.listTools()).map(v=>v.name);
 assert.equal(init.serverInfo.name,"rs_cross_scene_workbench");
 assert.ok(tools.includes("run_monitoring_panel"));
 console.log("RSPi",init.serverInfo.name,experiment,batch);
 const result=await client.callTool("run_monitoring_panel",{batch,experiment});
 if(result.isError)throw Error(JSON.stringify(result.content).slice(0,820));
 const receipt=result.structuredContent??JSON.parse(result.content[0].text);
 assert.equal(receipt.name,experiment);assert.equal(receipt.batch,batch);
 assert.equal(receipt.seal,release.monitoring[experiment]);
 const folder=join(dir,"panels",batch);
 assert.equal(receipt.sha256,createHash("sha256").update(readFileSync(join(folder,"closed.json"))).digest("hex"));
 writeFileSync(join(folder,"transport.json"),JSON.stringify({batch,experiment,server:init.serverInfo.name,tool:"run_monitoring_panel",
    release:server.args.at(-1),receipt},null,2)+"\n",{flag:"wx"});
 console.log(JSON.stringify(receipt));
}finally{await client.close()}
