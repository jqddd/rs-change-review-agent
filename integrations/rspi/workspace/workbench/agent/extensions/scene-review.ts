/** Local agent extension. The user's normal Pi profile and the project's trust setting are untouched. */
import {realpathSync,existsSync,readFileSync,readdirSync} from "node:fs";
import {join} from "node:path";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const project=join(root,"workbench/project");
const d=join(root,"comparison");
const requireLocal=createRequire(join(d,"review.mjs"));
function localProgress() {
  const out=[];
  for(const filename of readdirSync(join(d,"logs"))){
    const match=/^fresh-([0-9a-f]{16})\.log$/.exec(filename);
    if(!match)continue;
    const dir=existsSync(join(d,"shared",match[1]))?"shared":"live";
    if(existsSync(join(d,dir,match[1],"published.json")))continue;
    const lines=readFileSync(join(d,"logs",filename),"utf8").trim().split("\n");
    const row=lines.reverse().find(s=>s.startsWith('{"')&&s.endsWith('}'));
    if(!row)continue;
    try{
      const step=JSON.parse(row);
      if(!step.number)continue;
      const caption=({uncertain:"整批低置信",knn:"整批经验库",area:"整批面积",balanced:"每图至少一次",half:"半量复核"})[step.policy];
      const name=dir==="live"?"逐图对照":caption;
      const stage=step.state==="reviewed"?"已复核，待核验归档":
        existsSync(join(d,dir,match[1],"first-pass.order"))?"已锁定名额，待核验复核结果":"已记录至第 "+step.number+" 幅";
      out.push(name+" "+match[1].slice(-6)+" "+stage);
    }catch{}
  }
  return out.length?" 未归档批次包括 "+out.join("、")+"。":"";
}
export default function sceneReview(pi) {
  let busy=false;
  pi.registerCommand("scene-review",{
    description:"离线对照实验。status 查看状态，sample 跑前 4 幅，full 跑 128 幅，balanced 每图至少复核一次，pool 或 memory 共享名额，half 复核 1024 片，report 查看报告。",
    handler:async (args,ctx)=>{
      const mode=args.trim()||"status";
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("scene-review-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==project)return send("请先切换到 Scene C 建筑变化演示项目。","warning");
      if(mode==="status"||mode==="report"){
        const summary=join(d,"overview","published.json");
        const file=existsSync(summary)?summary:join(d,"published.json");
        if(existsSync(file)){
          const doc=JSON.parse(readFileSync(file,"utf8"));
          const note=mode==="status"?localProgress():"";
          return send(doc.message+" 请在报告页选择 "+doc.task+"。"+note,"info",{task:doc.task,report:doc.report});
        }
        const n=readdirSync(join(d,"pairs/test")).filter(x=>/^\d{3}\.json$/.test(x)).length;
        return send("Scene C 对照实验已登记，测试集候选输出已完成 "+n+"/128 幅。完整实跑核对完成后可查看报告。");
      }
      if(!["sample","full","publish","pool","memory","area","balanced","half","overview"].includes(mode))return send("支持 status、sample、full、pool、memory、area、balanced、half、report。","warning");
      if(mode==="overview"&&!existsSync(join(d,"overview","publication.json")))return send("结果汇总尚未完成。","warning");
      if(busy)return send("当前会话已有实验正在执行，请等待结果。","warning");
      if(!existsSync(join(d,"results.json")))return send("测试集还在冻结与计分，请稍后再试。","warning");
      busy=true;
      try {
        const cmd=requireLocal("./review.mjs");
        if(!cmd.canStart(ctx))throw Error("当前会话已有其他任务，或处于计划模式。请在空闲的执行会话中使用此命令。");
        ctx.ui.notify("正在本机执行 Scene C 对照实验，实验期间请保持会话运行。","info");
        // Keep the slash-command RPC responsive during long local inference.
        cmd.run(mode,pi,ctx).then(doc=>send(doc.message+" 请在报告页选择 "+doc.task+"。","info",
          {task:doc.task,report:doc.report,batch:doc.batch})).catch(err=>send(String(err.message),"error"))
          .finally(()=>{busy=false;});
      }catch(error){busy=false;send(String(error.message),"error");}
    }
  });
}
