// RSPi's official MCP client. Offline adapter and original local CPU tools only.
import {dirname,join} from "node:path";
import {readFileSync,realpathSync,writeFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
const here=import.meta.dirname,dir=dirname(here),root=dirname(dir);
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const [batch,job,seal]=process.argv.slice(2);
assert.match(batch,/^[a-f0-9]{16}$/);
assert.match(job,/^reuse-(fresh|mixed)$/);
assert.equal(hash(join(here,"release.json")),seal);
const spec=json(join(here,"release.json")).jobs[job];
const pkg=realpathSync(join(root,"RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/package.json"));
const sdk=realpathSync(join(dirname(pkg),"../pi-mcp/dist/index.js"));
const {McpClient,StdioTransport}=await import(pathToFileURL(sdk).href);
const registry=json(join(root,"workbench/agent/mcp.json")).mcpServers.rs_tasks;
assert.deepEqual(registry,json(join(dir,"release/endpoint.json")));
assert.equal(registry.cwd,join(root,"source"));
assert.ok(!registry.env.DEEPSEEK_API_KEY&&!registry.env.OPENAI_API_KEY);
const args=["-I","-B","-u",join(here,"worker.py"),job,batch,seal];
const client=new McpClient({name:"rs-reuse-rspi",version:"1.0",requestTimeoutMs:43200000});
const t=new StdioTransport({command:registry.command,args,cwd:registry.cwd,env:{...registry.env,
    PATH:"/usr/bin:/bin:/usr/sbin:/sbin",HOME:join(root,"workbench/home"),PI_OFFLINE:"1",LANG:"en_US.UTF-8"},
    inheritEnv:false,stderr:"pipe",onStderr:v=>{if(!v.includes("Processing request of type"))process.stderr.write(v)}});
let receipt,server;
try{
 const init=await client.connect(t),tools=(await client.listTools()).map(v=>v.name);
 server=init.serverInfo.name;
 assert.equal(server,"rs_cross_scene_reuse");
 assert.deepEqual(tools,["run_reuse_panel"]);
 console.log("RSPi",server,job,batch);
 const result=await client.callTool("run_reuse_panel",{batch,job});
 if(result.isError)throw Error(JSON.stringify(result.content).slice(0,650));
 receipt=result.structuredContent??JSON.parse(result.content[0].text);
}finally{await client.close()}
const folder=join(here,"runs",batch);
assert.deepEqual(receipt,{job,batch,registered:seal,count:spec.count,sha256:hash(join(folder,"closed.json"))});
writeFileSync(join(folder,"transport.json"),JSON.stringify({batch,job,server,tool:"run_reuse_panel",
    release:seal,entry:"rs-reuse",receipt},null,2)+"\n",{flag:"wx"});
console.log(JSON.stringify(receipt));
