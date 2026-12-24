// Use RSPi's actual Pi MCP dependency, private workbench configuration and offline stdio only.
import {dirname,join} from "node:path";
import {realpathSync,readFileSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
const dir=import.meta.dirname,root=dirname(dir),json=path=>JSON.parse(readFileSync(path,"utf8"));
const pkg=realpathSync(join(root,"RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/package.json"));
const sdk=realpathSync(join(dirname(pkg),"../pi-mcp/dist/index.js"));
const {McpClient,StdioTransport}=await import(pathToFileURL(sdk).href);
const server=json(join(root,"workbench/agent/mcp.json")).mcpServers.rs_tasks;
assert.deepEqual(server,json(join(dir,"release/endpoint.json")));
const release=json(join(dir,"release/workbench.json"));
assert.equal(server.cwd,join(root,"source"));
assert.equal(server.args[2],"mcp_services.cross_scene.gateway");
const [batch,mode,group,question=""]=process.argv.slice(2);
assert.ok(/^[a-f0-9]{16}$/.test(batch)&&["local","rules"].includes(mode));
const inputs=json(join(dir,"protocol",release.catalog,"requests.json"));
let keys=Object.keys(inputs);
if(group==="primary")keys=keys.filter(k=>inputs[k].group==="primary");
else if(group==="sample")keys=["primary","transfer","guard"].map(g=>keys.find(k=>inputs[k].group===g));
else if(group!=="all"){assert.ok(keys.includes(group));keys=[group]}
if(question)assert.equal(keys.length,1);
const client=new McpClient({name:"rs-tasks-rspi",version:"1.0",requestTimeoutMs:1800000});
const t=new StdioTransport({command:server.command,args:server.args,cwd:server.cwd,env:{...server.env,
    PATH:"/usr/bin:/bin:/usr/sbin:/sbin",HOME:join(root,"workbench/home"),PI_OFFLINE:"1",LANG:"en_US.UTF-8"},
    inheritEnv:false,stderr:"pipe",onStderr:v=>{if(!v.includes("Processing request of type"))process.stderr.write(v)}});
try {
 const init=await client.connect(t),tools=(await client.listTools()).map(v=>v.name);
 assert.equal(init.serverInfo.name,"rs_cross_scene_workbench");
 assert.deepEqual([...tools].sort(),["analyze_request","run_monitoring_panel"]);
 console.log("RSPi MCP",init.serverInfo.name,group,keys.length);
 const receipts=[];
 for (const key of keys) {
    const result=await client.callTool("analyze_request",{batch,key,mode,question});
    if(result.isError)throw Error(JSON.stringify(result.content).slice(0,650));
    const row=result.structuredContent??JSON.parse(result.content[0].text);
    assert.equal(row.key,key);assert.equal(row.batch,batch);
    const path=join(dir,"runs",batch,key,"result.json");
    assert.equal(row.checksum,createHash("sha256").update(readFileSync(path)).digest("hex"));
    receipts.push(row);
    console.log(JSON.stringify(row));
 }
 writeFileSync(join(dir,"runs",batch,"transport.json"),JSON.stringify({batch,group,mode,server:init.serverInfo.name,
    release:server.args.at(-1),tools,receipts,custom:!!question},null,2)+"\n",{flag:"wx"});
}finally{await client.close()}
