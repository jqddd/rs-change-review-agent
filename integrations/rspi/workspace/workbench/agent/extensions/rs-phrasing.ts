/** Resource-limited version of the existing local RSPi task panel. */
import {join} from "node:path";
import {realpathSync} from "node:fs";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const local=createRequire(join(root,"cross_scene/wording/host.mjs"));
export default function phrasing(pi) {
  let active=false;
  pi.registerCommand("rs-phrasing",{
    description:"18 类需求的换问法验证。仅运行规则组 rules-plain、rules-informal、rules-context。仅本机公开样例。",
    handler:async(args,ctx)=>{
      const mode=args.trim();
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("rs-phrasing-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==join(root,"workbench/project"))return send("仅限本机变化监测项目。","warning");
      try {
        const cmd=local("./host.mjs");
        if(active||!cmd.canStart(ctx))return send("请在本项目的新会话中执行。","warning");
        active=true;
        ctx.ui.notify("正在本机单批执行，持续检测进程内存和系统压力。请保留此会话。","info");
        cmd.run(mode,pi,ctx).then(doc=>send(doc.message+" 工作台报告编号 "+doc.task+"。","info",
          {task:doc.task,report:doc.report,batch:doc.batch})).catch(e=>send(e.message,"error")).finally(()=>{active=false});
      }catch(e){active=false;send(e.message,"error")}
    }
  });
}
