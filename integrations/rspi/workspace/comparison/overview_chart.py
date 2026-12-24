"""Budget curve for the experiment discussion, drawn from the archived counts."""
from evidence import D,load
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

def render_chart(out):
    m=load(D/"results.json")["metrics"]
    m["balanced"]=load(D/"coverage-results.json")["metrics"]
    W,H=1680,1080
    img=Image.new("RGB",(W,H),"#ffffff")
    d=ImageDraw.Draw(img)
    navy="#142f43"; muted="#4b6474"; grid="#d8e2e8"
    fixed="#6f8295"; local="#3360b1"; shared="#007865"; shade="#eff7f5"
    @lru_cache(None)
    def face(pt):
        return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc",pt)
    def text(x,y,s,pt=26,color=navy,anchor="lm"):
        d.text((x,y),str(s),font=face(pt),fill=color,anchor=anchor)
    def dot(x,y,r,color):
        d.ellipse((x-r,y-r,x+r,y+r),fill=color,outline="white",width=2)
    def line(x0,y0,x1,y1,color=grid,w=2):
        d.line((x0,y0,x1,y1),fill=color,width=w)
    text(66,55,"RSPI     /     SCENE C     /     LEVIR-CD",24,shared)
    text(1614,55,"128 对母图     ·     2,042 个有效窗口",24,muted,"rm")
    text(64,131,"复核次数相同，怎样分配更有效？",51)
    text(66,203,"所有有效窗口都先用 TinyCD 检测。横轴仅计算额外调用 SNUNet-C16 的次数。",28,muted)
    line(66,251,1614,251)
    x0,x1=161,1023
    y0,y1=864,375
    x=lambda count:x0+round(count/2042*(x1-x0))
    y=lambda value:y0-round((100*value-91.0)/.8*(y0-y1))
    for i in range(5):
        value=91+i*.2
        cy=y(value/100)
        line(x0,cy,x1,cy)
        text(x0-16,cy,f"{value:.1f}%",22,muted,"rm")
    for n in (0,128,256,512,1024,2042):
        cx=x(n)
        line(cx,y0,cx,y0+8,muted)
        text(cx,902,f"{n:,}",23,muted,"mm")
    text(x0-4,326,"微平均 F1",24,navy)
    for pos,label,color in [(342,"固定位置",fixed),(559,"每图低置信",local),(810,"整批低置信",shared)]:
        line(pos,326,pos+40,326,color,5)
        dot(pos+20,326,7,color)
        text(pos+53,326,label,23)
    for name,col in [("fixed",fixed),("uncertain",local),("pool_uncertain",shared)]:
        keys=["base"]+[name+"_"+str(k) for k in (1,2,4,8)]+["all"]
        pts=[(x(m[key]["reviews"]),y(m[key]["f1"])) for key in keys]
        d.line(pts,fill=col,width=5,joint="curve")
        for cx,cy in pts[1:-1]:dot(cx,cy,8,col)
    for item in ("base","all"):
        dot(x(m[item]["reviews"]),y(m[item]["f1"]),10,navy)
    text(184,y(m["base"]["f1"])+17,"仅初检",21,muted)
    text(1024,y(m["all"]["f1"])-30,f"全量 {100*m['all']['f1']:.3f}%",23,navy,"rm")
    dot(x(1024),y(m["pool_uncertain_8"]["f1"]),9,shared)
    text(x(1024),y(m["pool_uncertain_8"]["f1"])-29,f"{100*m['pool_uncertain_8']['f1']:.3f}%",22,shared,"mm")
    text(604,956,"额外复核次数",23,muted,"mm")
    d.rounded_rectangle((1094,299,1613,939),radius=14,fill=shade)
    text(1128,349,"复核 256 次时",32,navy)
    for pos,caption,anchor in [(1129,"分配方式","lm"),(1449,"F1","rm"),(1578,"覆盖母图","rm")]:
        text(pos,416,caption,22,muted,anchor)
    line(1130,449,1579,449,"#bdd4ce")
    for j,(label,key,color) in enumerate([
        ("固定位置","fixed_2",navy),("每图低置信","uncertain_2",local),("每图留一次","balanced",shared),
        ("整批低置信","pool_uncertain_2",shared),("整批经验库","pool_knn_2",navy)]):
        r=m[key];cy=492+j*65
        text(1129,cy,label,24,color)
        text(1449,cy,f"{100*r['f1']:.3f}%",23,color,"rm")
        text(1578,cy,str(r["parents_touched"])+" 幅",23,color,"rm")
    line(1130,797,1579,797,"#bdd4ce")
    text(1129,844,"覆盖指至少有一个窗口获得二次复核。",22,muted)
    text(1129,888,"每图留一次是事后探索的覆盖方案。",22,muted)
    line(66,991,1614,991)
    text(66,1033,"曲线连接各预算的实测候选重放结果。每图低置信与固定位置使用相同逐图上限，整批方案仅限制总次数。",23,muted)
    img.save(out)

if __name__=="__main__":render_chart(D/"logs"/"budget-chart.png")
