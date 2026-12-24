/** Explicit local commands on the dedicated RSPi workbench. No external chat endpoint. */
import {join} from "node:path";
import {realpathSync,existsSync} from "node:fs";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const panel=join(root,"cross_scene");
const requireLocal=createRequire(join(panel,"host.mjs"));
export default function localTasks(pi){
  let active=false;
  pi.registerCommand("rs-agent",{
    description:"遥感多任务核验。list 列出样本，ask 样本号 中文需求，sample 小样本，primary 18 类，all 全部含反例，control 固定对照，mixed 混排比较，generic 通用问题，sensors 多传感器，sensorcheck 多传感器关键词对照，check 规则联调，status 最近报告。独立复验使用 nextcontrol、nextbase、nextagent 和 nextmix。",
    handler:async(args,ctx)=>{
      const mode=args.trim()||"status";
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("rs-agent-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==join(root,"workbench/project"))return send("仅限本机 Scene C 工作台项目。","warning");
      try {
        const study=["nextprobe","nextcontrol","nextbase","nextagent","nextmix"].includes(mode);
        if(study&&!existsSync(join(panel,"confirmation/release.json")))return send("独立复验尚未登记。","warning");
        const cmd=requireLocal(study?"./confirm_host.mjs":"./host.mjs");
        const emit=doc=>send(doc.message+(doc.task?" 工作台报告编号 "+doc.task+"。":""),"info",{task:doc.task,report:doc.report,batch:doc.batch});
        if(["list","status","report"].includes(mode))return emit(cmd.status(mode));
        if(active||!cmd.canStart(ctx))return send("请在本机项目的空闲执行会话中运行。","warning");
        if(!study&&!["check","diagnostic","overview","all","primary","sample","control","mixed","generic","sensors","sensorcheck"].includes(mode)&&!/^ask P[a-f0-9]{9} .{1,260}$/u.test(mode))
            return send("可使用 list、ask 样本号 中文需求、sample、primary、all、control、mixed、generic、sensors、sensorcheck、check 或 status。","warning");
        if(!["check","diagnostic","overview","control","sensorcheck","nextcontrol","nextprobe"].includes(mode)&&!existsSync(join(panel,"planner/weights/model.safetensors")))
            return send("离线语言模型尚未通过校验。可用 check 执行规则联调。","warning");
        if(mode==="overview"&&!existsSync(join(panel,"metrics/report/publication.json")))return send("跨场景结论还在复核。","warning");
        active=true;
        ctx.ui.notify("正在本机运行任务并核对结果。请保持本会话开启。","info");
        cmd.run(mode,pi,ctx).then(emit).catch(err=>send(err.message,"error")).finally(()=>{active=false});
      }catch(e){active=false;send(e.message,"error")}
    }
  });
}
