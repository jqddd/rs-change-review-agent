// Non-interactive controller. Use the exact Pi MCP dependency installed by RSPi.

import {dirname,join} from "node:path";
import {realpathSync,readFileSync,existsSync} from "node:fs"; import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
const root=dirname(import.meta.dirname);
const pkg=realpathSync(join(root,"RSPi/packages/cli/node_modules/@earendil-works/pi-coding-agent/package.json"));
const piMcp=realpathSync(join(dirname(pkg),"../pi-mcp/dist/index.js"));
const {McpClient,StdioTransport}=await import(pathToFileURL(piMcp).href);
const conf=JSON.parse(readFileSync(join(root,"workbench/agent/mcp.json")));
const shared=process.argv[2]==="shared";
const cfg=shared?conf.mcpServers.scene_c_batch:conf.mcpServers.scene_c_study;
if(cfg.cwd!==join(root,"source") || cfg.args[2]!=="mcp_services.scene_c."+(shared?"shared":"study"))throw Error("Wrong workbench");
const client=new McpClient({name:"rspi-local-comparison",version:"1.0",requestTimeoutMs:shared?1800000:600000});
const transport=new StdioTransport({command:cfg.command,args:cfg.args,cwd:cfg.cwd,
  env:{...cfg.env,PATH:"/usr/bin:/bin",HOME:join(root,"workbench/home"),PI_OFFLINE:"1",LANG:"en_US.UTF-8"},inheritEnv:false,
  stderr:"pipe",onStderr:s=>{if(!s.includes("Processing request of type"))process.stderr.write(s);}});
async function invoke(tool,args){
 const reply=await client.callTool(tool,args);
 if(reply.isError)throw Error(JSON.stringify(reply.content).slice(0,1024));
 const x=reply.structuredContent??JSON.parse(reply.content[0].text);
 console.log(JSON.stringify(x));
 return x;
}
try {
 const session=await client.connect(transport);
 const tools=(await client.listTools()).map(x=>x.name);
 console.log("RSPi",session.serverInfo.name,tools.join(","));
 const [split,...args]=process.argv.slice(2);
 function numbers(first,last,limit) {
   const lo=Number(first),hi=Number(last);
   if(!Number.isInteger(lo)||!Number.isInteger(hi)||lo<1||lo>hi||hi>limit)throw Error("Bad scene range");
   return Array.from({length:hi-lo+1},(_,i)=>i+lo);
 }
 if(split==="shared"){
   const [batch,policy]=args;
   if(!/^[0-9a-f]{16}$/.test(batch)||!["uncertain","knn","area","balanced","half"].includes(policy))throw Error("Bad shared batch");
   const memory_pin=policy==="knn"?createHash("sha256").update(readFileSync(join(import.meta.dirname,"library.json"))).digest("hex"):"";
   for(const number of numbers(1,128,128)){
     const result=await invoke("review_shared",{number,batch,policy,memory_pin});
     if(result.number!==number||result.batch!==batch||result.policy!==policy||
       (number<128&&(result.reviews!==0||result.state!=="first_pass"))||
       (number===128&&(result.state!=="reviewed"||result.reviews!==(policy==="half"?1024:256))))throw Error("Shared review mismatch");
   }
 }else if(split==="live"){
   const [batch,start,end,policy="both",cap="2"]=args;
   const budget=Number(cap);
   if(!/^[0-9a-f]{16}$/.test(batch)||!["both","fixed","uncertain","uniform","area","history","knn","promotion"].includes(policy)
      ||![1,2,4,8].includes(budget))throw Error("Bad batch, policy or limit");
   const sha=(f)=>createHash("sha256").update(readFileSync(join(import.meta.dirname,f))).digest("hex");
   for(const number of numbers(start,end,128)) {
     const modes=policy==="both"?(number%2?["fixed","uncertain"]:["uncertain","fixed"]):[policy];
     for (const method of modes) {
       const memory_pin=["fixed","history","knn","promotion"].includes(method)?sha("library.json"):"";
       const stem=join("live",batch,String(number).padStart(3,"0")+"-"+method+"-"+budget);
       const target=join(import.meta.dirname,stem+".json");
       if(existsSync(target)){
         const old=JSON.parse(readFileSync(target));
         const order=JSON.parse(readFileSync(join(import.meta.dirname,stem+".order")));
         if(old.config!==sha("study.json")||order.memory_pin!==memory_pin||old.order_sha256!==sha(stem+".order")
            ||old.number!==number||old.budget!==budget||old.batch!==batch||old.policy!==method)
           throw Error("Run identity mismatch");
         console.log(JSON.stringify({state:"verified-existing",number,policy:method,budget,batch}));
         continue;
       }
       await invoke("review_parent",{number,policy:method,budget,batch,memory_pin});
     }
   }
 } else {
   if(!["test","val"].includes(split))throw Error("Expected val, test or live");
   for(const number of numbers(args[0]??1,args[1]??1,split==="test"?128:64))
     await invoke("measure_parent",{split,number});
 }
} finally {await client.close();}
