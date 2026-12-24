/** Only for the supplementary local, matched comparisons on the existing RSPi project. */
import {join} from "node:path";
import {realpathSync,existsSync} from "node:fs";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const panel=join(root,"cross_scene");
const local=createRequire(join(panel,"ds_run_host.mjs"));
export default function deepseekRun(pi) {
  let active=false;
  pi.registerCommand("rs-deepseek-run",{
    description:"仅限已授权的公开测试。使用官方 DeepSeek 规划并计费，影像和推理留在本机。dsprobe 验证，dsfresh 新图，dsmix 九类混排，dsbase 原调度。",
    handler:async(args,ctx)=>{
      const mode=args.trim();
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("rs-deepseek-run-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==join(root,"workbench/project"))return send("仅限本机变化监测项目。","warning");
      if(!["dsprobe","dsfresh","dsmix","dsbase"].includes(mode))return send("仅支持 dsprobe、dsfresh、dsmix、dsbase。","warning");
      if(!existsSync(join(panel,"deepseek/lock.json")))return send("尚未登记。","warning");
      try {
        if(!existsSync(join(panel,"deepseek/relay.json")))return send("本次临时授权已结束。","warning");
        const cmd=local("./ds_run_host.mjs");
        if(active||!cmd.canStart(ctx))return send("请在本项目空闲的新会话中执行。","warning");
        active=true;
        ctx.ui.notify("仅对公开数据执行 DeepSeek 对照。请保持本会话开启。","info");
        cmd.run(mode,pi,ctx).then(doc=>send(doc.message+" 工作台报告编号 "+doc.task+"。","info",
          {task:doc.task,report:doc.report,batch:doc.batch})).catch(e=>send(e.message,"error")).finally(()=>{active=false});
      }catch(e){active=false;send(e.message,"error")}
    }
  });
}
