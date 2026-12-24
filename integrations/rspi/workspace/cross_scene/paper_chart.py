"""Render a static scientific figure directly from the verified workbench tables."""
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

def render_figure(path,h,rec):
    A=h["summary"]["agent"]
    F=h["summary"][h["primary"]]
    T=h["summary"][h["manual"]]
    C=h["bootstrap"]["versus_reselected"]
    p=lambda v:f'{v*100:.2f}%'
    diff=lambda x:f"{x*100:+.2f}"
    W,H=1792,1228
    im=Image.new("RGB",(W,H),"#FFFFFF")
    d=ImageDraw.Draw(im)
    ink="#142D3F";text="#354E61";grey="#607485";line="#D7E2E8";soft="#F2F6F8"
    teal="#007567";orange="#A94C19";shade="#E5F3F0";purple="#624C8A"
    @lru_cache(None)
    def face(size,bold):
        return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",size,index=int(bold))
    def put(x,y,s,sz=27,c=ink,strong=False,anchor="lm",limit=None):
        f=face(sz,strong);s=str(s)
        while limit and f.getlength(s)>limit and sz>19:
            sz-=1;f=face(sz,strong)
        box=d.textbbox((x,y),s,font=f,anchor=anchor)
        if box[0]<0 or box[2]>=W or (limit and box[2]-box[0]>limit+3):
            raise ValueError("chart text overflow "+s)
        d.text((x,y),s,font=f,anchor=anchor,fill=c)
    def dash(x,y,x1,y1,color=line,w=2):
        d.line((x,y,x1,y1),color,w)
    def dot(x,y,color,box=False):
        shape=[x-10,y-10,x+10,y+10]
        if box:d.rectangle(shape,fill=color,outline="#FFFFFF",width=2)
        else:d.ellipse([x-12,y-12,x+12,y+12],fill=color,outline="#FFFFFF",width=2)
    d.rectangle([0,0,14,H],fill=teal)
    put(78,60,"RSPi    /    遥感变化监测",25,teal,True)
    put(1710,60,f'6 个数据源     5 类目标     {h["coverage"]["total"]} 对图     {h["coverage"]["changes"]} 次任务切换',25,grey,anchor="rm")
    put(76,135,"混合请求下，按目标选择模型与固定流程的差距",47,ink,True)
    put(78,201,f'按目标等权汇总变化范围 F1。共同评分 {h["n"]} 对，未得到同网格结果 {len(h["missing"])} 对。',26,grey)
    dash(78,244,1710,244)
    for x,head,num,color,width in [(82,"Agent 宏 F1",p(A["macro_f1"]),teal,288),
              (453,"最强尺寸固定组合",p(F["macro_f1"]),ink,315),
              (860,"差值（百分点）",diff(h["gap"]),teal if h["gap"]>=0 else orange,305),
              (1229,"差值的 95% 区间（百分点）",f'[{diff(C["low"])}, {diff(C["high"])}]' if C['included'] else '无定义',ink,465)]:
        put(x,296,head,26,grey,False,limit=width)
        put(x,365,num,52,color,True,limit=width)
    dash(78,425,1710,425)
    put(82,482,"五类目标的变化范围 F1",33,ink,True)
    dot(1107,481,teal);put(1132,481,"Agent",25,teal,True)
    dot(1282,481,orange,True);put(1307,481,"同一固定组合",25,orange,True)
    put(1702,481,"差值（百分点）",25,text,anchor="rm")
    tags=(("道路","25"),("综合地物","48 + 48"),("地类语义","20"),("森林","332"),("耕地","120"))
    x0=429;x1=1158
    for i in range(6):
        x=x0+(x1-x0)*i/5
        put(x,556,str(i*20)+"%",23,grey,anchor="mm")
        dash(x,590,x,942,line,2)
    put(82,556,"目标",23,grey)
    put(353,556,"输入图对",23,grey,anchor="rm")
    put(1322,556,"Agent",23,teal,True,anchor="rm")
    put(1497,556,"固定",23,orange,True,anchor="rm")
    put(1702,556,"Agent 减固定",23,grey,anchor="rm")
    for i,(tag,n) in enumerate(tags):
        a=rec["scores"]["agent"]["tasks"][tag];f=rec["scores"][h["primary"]]["tasks"][tag]
        y=617+i*76
        put(82,y,tag,28,ink,True)
        put(353,y,n,26,grey,anchor="rm")
        ax=x0+(x1-x0)*a;fx=x0+(x1-x0)*f
        dash(min(ax,fx),y,max(ax,fx),y,"#ADC5CB",8)
        if abs(ax-fx)<23:dot(fx,y+9,orange,True);dot(ax,y-9,teal)
        else:dot(fx,y,orange,True);dot(ax,y,teal)
        put(1322,y,p(a),28,teal,True,"rm")
        put(1497,y,p(f),28,orange,False,"rm")
        put(1702,y,diff(a-f) if abs(a-f)>.00005 else "0.00",28,teal if a>f else orange if a<f else grey,True,"rm")
    d.rounded_rectangle([76,977,1713,1081],radius=16,fill=soft)
    put(104,1027,"给定正确任务类别的固定表",26,purple,True)
    put(514,1027,p(T["macro_f1"]),34,purple,True)
    put(744,1027,f'Agent 与其相差 {diff(A["macro_f1"]-T["macro_f1"])} 个百分点',27,text,False,limit=607)
    put(1677,1027,f'极端下界差值 {diff(h["worst_case"]["gap"])}',24,text,False,"rm",337)
    put(82,1130,f'固定组合从 12 个方案中事后选优。256 和 512 像素输入分别用 {F["description"].replace(" / ","、")}。综合地物两来源等权。',24,text,limit=1622)
    put(82,1177,"按数据源分层、按母图配对重抽 5,000 次，每次重新选优。极端下界把未交付图对的所有像素计错。",24,grey,limit=1625)
    im.save(path,format="PNG",optimize=True)
