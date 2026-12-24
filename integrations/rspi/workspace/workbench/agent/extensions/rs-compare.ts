/** Only for the supplementary local, matched comparisons on the existing RSPi project. */
import {join} from "node:path";
import {realpathSync,existsSync} from "node:fs";
import {createRequire} from "node:module";
const root="__RS_WORKBENCH_ROOT__";
const panel=join(root,"cross_scene");
const local=createRequire(join(panel,"paired_host.mjs"));
export default function paired(pi) {
  let active=false;
  pi.registerCommand("rs-compare",{
    description:"遥感补充对照。guideonly 仅产物说明，memoryonly 仅历史成绩，joinedbase 九类同序原调度，joinedrule 九类同序关键词。",
    handler:async(args,ctx)=>{
      const mode=args.trim();
      const send=(text,level="info",extra={})=>{
        pi.appendEntry("rs-compare-outcome",{mode,text,level,...extra});
        ctx.ui.notify(text,level);
      };
      if(realpathSync(ctx.cwd)!==join(root,"workbench/project"))return send("仅限本机变化监测项目。","warning");
      if(!["joinedbase","joinedrule","guideonly","memoryonly"].includes(mode))return send("仅支持 guideonly、memoryonly、joinedbase 和 joinedrule。","warning");
      if(!existsSync(join(panel,"paired/lock.json")))return send("补充对照还未冻结。","warning");
      try {
        const cmd=local("./paired_host.mjs");
        if(active||!cmd.canStart(ctx))return send("请在本项目空闲的新会话中执行。","warning");
        active=true;
        ctx.ui.notify("正在本机执行同序对照。请保持本会话开启。","info");
        cmd.run(mode,pi,ctx).then(doc=>send(doc.message+" 工作台报告编号 "+doc.task+"。","info",
          {task:doc.task,report:doc.report,batch:doc.batch})).catch(e=>send(e.message,"error")).finally(()=>{active=false});
      }catch(e){active=false;send(e.message,"error")}
    }
  });
}
