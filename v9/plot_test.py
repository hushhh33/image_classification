"""Render the aggregate confusion matrix and ROC. Uses Microsoft YaHei or a supplied CJK font."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,os
base=Path(__file__).resolve().parent
r=json.loads((base/'test_summary.json').read_text())
S=2
im=Image.new('RGB',(1500*S,760*S),'white');d=ImageDraw.Draw(im)
ink='#142f43';teal='#006e70';muted='#456079';orange='#c24819'
def label(x,y,s,size=24,c=ink,bold=False,anchor='mm'):
    font=ImageFont.truetype(os.getenv('CJK_BOLD' if bold else 'CJK_REGULAR','C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc'),size*S)
    d.text((x*S,y*S),s,font=font,fill=c,anchor=anchor)
def line(pts,c,w=2):
    d.line([(int(x*S),int(y*S)) for x,y in pts],fill=c,width=w*S)
label(46,48,'锁定模型  /  Test 全集',34,ink,True,'lm')
label(1450,48,'202 例    ·    CVST 为阳性    ·    阈值 0.35',24,muted,False,'rm')
line([(45,92),(1455,92)],'#cddbe1')
label(48,138,'混淆矩阵',29,ink,True,'lm')
label(760,138,'ROC 曲线',29,ink,True,'lm')
label(1430,138,f"曲线下面积  {r['auc']:.4f}",25,teal,True,'rm')
for j,cls in enumerate(['CVST','PICH']):
    label(285+j*218,207,'预测 '+cls,22,muted)
    label(93,329+j*170,'实际 '+cls,22,ink,True)
    for k in range(2):
        x=180+k*218;y=248+j*170
        val=r[['tp','fn','fp','tn'][2*j+k]]
        d.rounded_rectangle((x*S,y*S,(x+209)*S,(y+161)*S),radius=12*S,fill=teal if j==k else '#fae9dc')
        col='white' if j==k else '#80310d'
        label(x+104,y+58,str(val),48,col,True)
        label(x+104,y+119,f"{val/[52,150][j]:.2%}",23,col)
label(395,638,'每行百分比按该真实类别的总数计算',21,muted)
x0=849;y0=620;W=540;H=410
for i in range(6):
    x=x0+W*i/5;y=y0-H*i/5
    line([(x,y0),(x,y0-H)],'#dee6ec',1);line([(x0,y),(x0+W,y)],'#dee6ec',1)
    label(x,y0+27,f'{i/5:.1f}',19,muted);label(x0-34,y,f'{i/5:.1f}',19,muted)
for i in range(0,100,4):
    line([(x0+W*t/100,y0-H*t/100) for t in (i,i+2)],'#94a8b4',2)
line([(x0,y0-H),(x0,y0),(x0+W,y0)],muted)
line([(x0+W*a/150,y0-H*b/52) for a,b in r['roc_counts']],teal,4)
x=x0+W*r['fp']/150;y=y0-H*r['tp']/52
d.ellipse(((x-10)*S,(y-10)*S,(x+10)*S,(y+10)*S),fill=orange,outline='white',width=3*S)
label(1119,699,'假阳性率（1 − 特异度）',22,ink)
label(752,417,'真\n阳\n性\n率',21,ink)
label(1190,548,'●  固定阈值 0.35',23,orange,True)
label(1190,586,f"FPR {r['fp']/150:.1%}   /   TPR {r['tp']/52:.1%}",19,muted)
im.resize((1500,760),Image.Resampling.LANCZOS).save(base/'NCCT_Test_ROC.png')
