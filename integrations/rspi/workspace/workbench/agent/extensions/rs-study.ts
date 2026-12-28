/** Resource-limited version of the existing local RSPi task panel. */
import {join} from "node:path";
import {realpathSync} from "node:fs";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const local=createRequire(join(root,"cross_scene/active_comparison/host.mjs"));
export default function study(pi) {
  let active=false;
  pi.registerCommand("rs-study",{
    description:"已核验的本机跨任务对照汇总。输入 /rs-study study 查看。不会调用模型。",
    handler:async(args,ctx)=>{
      const mode=args.trim();
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("rs-study-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==join(root,"workbench/project"))return send("仅限本机变化监测项目。","warning");
      try {
        const cmd=local("./host.mjs");
        if(active||!cmd.canStart(ctx))return send("请在本项目的新会话中执行。","warning");
        active=true;
        ctx.ui.notify("正在核对本机对照报告。","info");
        cmd.run(mode,pi,ctx).then(doc=>send(doc.message+" 工作台报告编号 "+doc.task+"。","info",
          {task:doc.task,report:doc.report,batch:doc.batch})).catch(e=>send(e.message,"error")).finally(()=>{active=false});
      }catch(e){active=false;send(e.message,"error")}
    }
  });
}
