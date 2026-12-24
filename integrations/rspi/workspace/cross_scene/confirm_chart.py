"""Draw the static research figure from the same five-goal, paired statistics as the report."""
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from confirm_reader import pc,diff,label,interval,paths_for,cm

@lru_cache(None)
def font(n,bold):
    return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",n,index=int(bold))
def figure(path,doc):
    results=doc["result"]
    views=paths_for("fresh",results)
    m=views[0]
    w,h=1840,1236
    paper="#ffffff";ink="#132E3E";faint="#566C77";rule="#D4E0E3";green="#006C60";orange="#954315";wash="#F0F6F5"
    pic=Image.new("RGB",(w,h),paper);draw=ImageDraw.Draw(pic)
    def put(x,y,s,n=25,c=ink,b=False,align="l",limit=None):
        s=str(s);f=font(n,b)
        while limit and f.getlength(s)>limit and n>18:n-=1;f=font(n,b)
        pos=(x,y);anchor=align+"m"
        region=draw.textbbox(pos,s,font=f,anchor=anchor)
        if region[0]<0 or region[2]>w or region[1]<0 or region[3]>h or (limit and region[2]-region[0]>limit+2):
            raise ValueError("chart overflow "+s)
        draw.text(pos,s,c,f,anchor=anchor)
    def stroke(x0,y0,x1,y1,c=rule,s=2):draw.line([x0,y0,x1,y1],fill=c,width=s)
    def split(y):stroke(74,y,1765,y)
    def dot(x,y,kind):
        if kind:draw.ellipse([x-11,y-11,x+11,y+11],fill=green)
        else:draw.rectangle([x-9,y-9,x+9,y+9],fill=orange)
    def change(x):return green if x>0 else orange if x<0 else faint
    put(74,55,"遥感变化监测    /    本机 RSPi 工作台",25,green,True)
    put(1765,55,f'7 个公开来源    ·    5 类目标    ·    {results["n"]} 对新图    ·    50 种新问法',24,faint,False,"r")
    put(72,125,"混合请求下的变化范围精度与任务交付",48,ink,True)
    put(75,190,f'主比较覆盖 {m["samples"]}/{results["n"]} 对图。每个目标等权，尺寸固定流程对 256 和 512 像素输入分别使用 {label(m["method"]).replace(" / ","、")}。',26,faint,limit=1685)
    split(231)
    for x,title,num,c,limit in [(78,"参考调度宏 F1",pc(m["agent"]),green,321),(460,"最强尺寸固定组合",pc(m["fixed"]),orange,336),
               (864,"差值（百分点）",diff(m["gap"]),change(m["gap"]),299),(1240,"差值的 95% 区间（百分点）",interval(m["interval"]),ink,504)]:
        put(x,280,title,26,faint,limit=limit);put(x,345,num,53,c,True,limit=limit)
    split(398)
    put(78,450,"各目标的变化类 F1",31,ink,True)
    dot(1128,451,True);put(1151,450,"参考调度",24,green,True)
    dot(1342,451,False);put(1364,450,"同一固定组合",24,orange,True)
    put(1754,450,"差值 · 百分点",23,faint,False,"r")
    lo,hi=401,1150
    for i in range(6):
        x=lo+(hi-lo)*i/5
        put(x,514,f"{20*i}%",22,faint,False,"m");stroke(x,545,x,868)
    put(80,514,"目标",23,faint)
    put(309,514,"共同图对",23,faint,False,"r")
    for x,text in [(1330,"参考"),(1532,"固定"),(1754,"参考减固定")]:put(x,514,text,23,faint,False,"r")
    for idx,v in enumerate(m["breakdown"]):
        y=571+67*idx
        a=v["a"];b=v["b"]
        ax=lo+a*(hi-lo);bx=lo+b*(hi-lo)
        put(79,y,v["goal"],27,ink,True);put(309,y,v["n"],26,faint,False,"r")
        stroke(min(ax,bx),y,max(ax,bx),y,"#B6C8CE",7)
        dy=12 if abs(ax-bx)<27 else 0
        dot(ax,y-dy,True);dot(bx,y+dy,False)
        put(1330,y,pc(a),28,green,True,"r")
        put(1532,y,pc(b),28,orange,False,"r")
        put(1754,y,diff(a-b),27,change(a-b),True,"r")
    draw.rectangle([74,903,1763,1064],fill=wash)
    delivery={k:v["overall"]["correct_delivery"] for k,v in results["delivery"].items()}
    put(102,946,"按目标交付",26,ink,True)
    for x,k,caption in [(396,"agent","参考调度"),(822,"original","原调度"),(1252,"rules","固定关键词")]:
        v=delivery[k];put(x,946,caption,25,faint);put(x+151,946,f'{v["n"]}/{v["requests"]}',31,green if k=="agent" else ink,True,limit=240)
    put(102,1019,"更强固定对照",26,ink,True)
    put(396,1019,f'用正确任务类别查表，宏 F1 为 {pc(views[3]["fixed"])}。全模型投票为 {pc(views[4]["fixed"])}。缺失掩膜像素全错时，主差值为 {diff(views[5]["gap"])} 个百分点。',24,ink,limit=1336)
    put(77,1117,"从 12 个尺寸固定组合中事后选优。分来源、按母图配对重抽 5,000 次，每次重选。综合地物和森林的两个来源各占该目标的一半。",24,faint,limit=1683)
    put(77,1177,"按目标交付包含待人工复核的有效产物。参考调度增加产物说明，在双候选时提供 12 对历史图的汇总成绩。训练集与地理重叠尚未排除。",24,faint,limit=1683)
    pic.save(path,format="PNG",optimize=True)
