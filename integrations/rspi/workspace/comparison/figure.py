"""Render the scientific results chart from measured counts for the RSPi native report."""
import math
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont

def render(path,results,live):
    W,H=1512,966
    img=Image.new("RGB",(W,H),"#ffffff")
    d=ImageDraw.Draw(img)
    ink="#172f40"; muted="#4b6474"; line="#d6e1e6"
    fixed="#617b91"; teal="#007765"; dark="#064a48"; warn="#aa472a"; blue="#3165a0"
    @lru_cache(None)
    def font(size,bold):
        return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",size,index=int(bold))
    def text(x,y,body,size=27,fill=ink,bold=False,anchor="lm"):
        d.text((x,y),str(body),font=font(size,bold),fill=fill,anchor=anchor)
    def rule(x0,y,x1,clr=line,width=2):
        d.line((x0,y,x1,y),fill=clr,width=width)
    def rect(x0,y0,x1,y1,fill):
        d.rectangle((x0,y0,x1,y1),fill=fill)
    full=len(live["parents"])==128
    diff=live["difference"]
    A=live["policies"]["uncertain"]["metrics"]
    B=live["policies"]["fixed"]["metrics"]
    base=live["baseline"]
    N=len(live["parents"])
    text(64,54,"SCENE C    /    LEVIR-CD    /    RSPI",22,teal,True)
    text(W-64,54,f"{N} 对母图    ·    {live['eligible']:,} 个有效窗口",23,muted,False,"rm")
    text(64,129,"同样的复核次数，怎样选窗口？" if full else "复核选片对照    /    前 4 对母图",46,ink,True)
    text(64,196,f"每幅图最多复核 2 个窗口。与固定位置相比，低置信优先{('少错' if diff['saved']>=0 else '多错')} {abs(diff['saved']):,} 个像素。",28,ink)
    rule(64,246,W-64)
    text(64,292,"相比 TinyCD 直出，少错的像素数",29,ink,True)
    text(1116,292,"复核次数",23,muted,False,"rm")
    text(1281,292,"F1",23,muted,False,"rm")
    text(W-64,292,"IoU",23,muted,False,"rm")
    if full:
        m=results["metrics"]
        rows=[("固定位置",B,fixed),("按面积",m["area_2"],blue),("按低置信",A,teal),
              ("全量复核",m["all"],dark)]
    else:
        rows=[("固定位置",B,fixed),("按低置信",A,teal)]
    left,right=287,837
    lo=min([v["saved"] for _,v,_ in rows]+[0]); hi=max([v["saved"] for _,v,_ in rows]+[0])
    def x(val):return left+int((right-left)*(val-lo)/max(1,hi-lo))
    gap=76 if full else 118
    start=364 if full else 390
    d.line((x(0),start-32,x(0),start+gap*(len(rows)-1)+32),fill=line,width=2)
    for i,(name,r,col) in enumerate(rows):
        y=start+i*gap
        text(64,y,name,28,ink,name=="按低置信")
        v=r["saved"]
        rect(min(x(0),x(v)),y-15,max(x(0),x(v)),y+15,col if v>=0 else warn)
        text(977,y,f"{v:,}",25,col if v>=0 else warn,True,"rm")
        text(1116,y,f"{r['reviews']:,}",24,ink,False,"rm")
        text(1281,y,f"{100*r['f1']:.2f}%",24,ink,False,"rm")
        text(W-64,y,f"{100*r['iou']:.2f}%",24,ink,False,"rm")
    rule(64,648,W-64)
    text(64,699,"低置信优先与固定位置逐图对比",27,ink,True)
    groups=[("改善",diff["better"],teal),("持平",diff["tied"],"#cedce2"),("变差",diff["worse"],warn)]
    start_x=64
    for label,v,color in groups:
        end_x=start_x+round(v/N*(W-128))
        if v:rect(start_x,749,end_x-1,782,color)
        start_x=end_x
    for x0,(caption,v,col) in zip([64,547,1028],groups):
        text(x0,824,caption+"  "+str(v)+" 幅",26,col if caption!="持平" else muted,True)
    text(64,907,f"错误数 = 误报 + 漏检。TinyCD 直出共错 {base['errors']:,} 个像素，F1 为 {100*base['f1']:.2f}%。" +
           ("仅作同域复验。" if full else "样例仅验证操作。"),23,muted)
    img.save(path)

def render_distribution(path,exposure,policy,measured,delta):
    """Show exactly which source images got more or fewer than two reviews."""
    W,H=1512,938
    image=Image.new("RGB",(W,H),"#ffffff")
    d=ImageDraw.Draw(image)
    ink="#172f40"; muted="#516876"; teal="#006c61"; line="#d1e0e5"
    @lru_cache(None)
    def font(px):return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",px)
    def text(x,y,body,px=26,fill=ink,anchor="lm"):
        d.text((x,y),str(body),font=font(px),fill=fill,anchor=anchor)
    name={"uncertain":"低置信优先","knn":"经验库近邻","area":"变化面积优先","balanced":"每图至少复核一次","half":"按低置信排序"}[policy]
    text(60,57,"SCENE C    /    LEVIR-CD    /    RSPI",22,teal)
    text(W-60,57,name+f"    ·    整批共享 {sum(exposure):,} 次复核",24,muted,"rm")
    text(60,132,"复核名额分到了哪些图上？",47)
    text(60,204,f"128 对母图全部完成初检。{int((exposure>0).sum())} 对得到复核，{int((exposure==0).sum())} 对保留初检结果，最多一对复核 {int(max(exposure))} 次。",28)
    d.line((60,253,W-60,253),fill=line,width=2)
    text(60,301,"按测试集序号排列，格内数字为复核次数",23,muted)
    for j,(tag,c) in enumerate([("0 次","#e9eef1"),("1 至 2 次","#91cfc2"),("3 至 5 次","#247a77"),("6 次及以上","#123d55")]):
        x=763+168*j
        d.rectangle((x,288,x+24,312),fill=c)
        text(x+34,300,tag,21,ink)
    for i,count in enumerate(exposure):
        r,c=divmod(i,16)
        x=230+c*76
        y=357+r*55
        if c==0:text(63,y+22,f"{i+1:03d} – {i+16:03d}",21,muted)
        color="#e9eef1" if count==0 else "#91cfc2" if count<=2 else "#247a77" if count<=5 else "#123d55"
        d.rounded_rectangle((x,y,x+68,y+47),radius=5,fill=color)
        text(x+34,y+23,int(count),24,"#ffffff" if count>2 else ink,"mm")
    d.line((60,831,W-60,831),fill=line,width=2)
    note=(f"相对全量多错 {-delta['saved']:,} 个像素，少调用 1,018 次复核模型" if policy=="half"
          else f"与每图固定位置相比，净减少 {delta['saved']:,} 个错误像素")
    text(60,883,f"F1 为 {100*measured['f1']:.3f}%    ·    {note}    ·    6 个窗口因纹理不足排除",24,ink)
    image.save(path)
