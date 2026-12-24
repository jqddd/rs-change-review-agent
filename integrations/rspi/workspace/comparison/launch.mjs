// Read the command parameters once. An editor save cannot restart the experiment.
import {spawn} from "node:child_process";
import {closeSync,openSync,readFileSync} from "node:fs";
import {join} from "node:path";
const dir=import.meta.dirname;
const file=join(dir,"logs","command-"+Date.now()+"-"+process.pid+".log");
const fd=openSync(file,"wx",0o600);
const cmd=spawn(process.execPath,[join(dir,"invoke.mjs"),process.argv[2]],{
   stdio:["inherit","inherit",fd],env:process.env
});
closeSync(fd);
cmd.once("error",err=>{console.error(err.message);process.exitCode=1;});
cmd.once("exit",(code,signal)=>{
  if(code!==0){
    console.error(readFileSync(file,"utf8").split("\n").slice(-12).join("\n"));
    console.error("请检查运行记录",file,signal??"");
  }
  process.exitCode=code??1;
});
