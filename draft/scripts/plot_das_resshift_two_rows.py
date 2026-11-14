"""Render the saved two-row ResShift figure without model inference."""

from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'draft'
FONT = ROOT / 'draft/fonts'
CN = FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc')
CNB = FontProperties(fname=r'C:\Windows\Fonts\msyhbd.ttc')
EN = FontProperties(fname=str(FONT / 'InstrumentSans-Regular.ttf'))
ENB = FontProperties(fname=str(FONT / 'InstrumentSans-Bold.ttf'))
plt.rcParams.update({'mathtext.fontset':'stix', 'axes.unicode_minus':False})
INK, MUTED, TEAL, AMBER = '#18313f', '#6a7c88', '#087e8b', '#ba6a38'
LINE, LIGHT, PALE = '#d7e2e6', '#f5f9fa', '#f9f5f0'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="New PNG output path; existing files are preserved.")
output = parser.parse_args().output
if output.exists():
    parser.error(f"Output already exists: {output}")

fig = plt.figure(figsize=(20, 12.6), facecolor='white')
ax = fig.add_axes([0,0,1,1], xlim=(0,20), ylim=(0,12.6))
ax.axis('off')
texts=[]
def text(x,y,s,size=12,color=INK,ha='left',va='center',font=CN,**kw):
    obj=ax.text(x,y,s,fontsize=size,color=color,ha=ha,va=va,fontproperties=font,**kw)
    texts.append(obj)
    return obj

def line(points,color=LINE,lw=1.0,style='-',z=1):
    ax.plot(*np.array(points).T,color=color,lw=lw,ls=style,zorder=z)

def arrow(points,color=INK,lw=1.2,style='-',head=12,z=2):
    if len(points)>2:
        line(points[:-1],color,lw,style,z)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=head,
                 color=color,linewidth=lw,linestyle=style,shrinkA=0,shrinkB=0,zorder=z))

def box(x,y,w,h,face='white',edge=LINE,lw=.9,r=.07):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=face,edgecolor=edge,lw=lw)
    ax.add_patch(p)
    return p


p=ROOT/'outputs/das_4gpu_test_gpu7'
m=json.loads((p/'evaluation_results.json').read_text())
assert m['status']=='completed' and m['prediction_shape']==[36,128,4096]
sample=28; cs=slice(80,128); ts=slice(500,900)
X,Y,P=[np.array(np.load(p/m[k],mmap_mode='r',allow_pickle=False)[sample,cs,ts],dtype=np.float64)
       for k in ('inputs_path','targets_path','predictions_path')]
assert X.shape==Y.shape==P.shape==(48,400)
assert all(np.isfinite(a).all() for a in (X,Y,P))
r=X-Y
baseline=np.linalg.norm(r)/np.linalg.norm(Y)
relative=np.linalg.norm(P-Y)/np.linalg.norm(Y)
corr=np.corrcoef(P.ravel(),Y.ravel())[0,1]
assert relative<.1 and corr>.995 and relative<baseline
cfg=m['diffusion_config']
assert cfg['steps']==15 and cfg['kappa']==2 and cfg['predict_type']=='xstart'
start=min(cfg['min_noise_level']/cfg['kappa'],cfg['min_noise_level'])
eta=(start*(cfg['etas_end']/start)**(np.linspace(0,1,15)**cfg['schedule_kwargs']['power']))**2
rng=np.random.default_rng(20261108); state=Y.copy(); previous=0.; states={}
for i,e in enumerate(eta,1):
    state=state+(e-previous)*r+cfg['kappa']*np.sqrt(e-previous)*rng.standard_normal(Y.shape)
    if i in (3,9,15): states[i]=state.copy()
    previous=e
standardized=(state-Y-eta[-1]*r)/(cfg['kappa']*np.sqrt(eta[-1]))
assert abs(standardized.mean())<.04 and abs(standardized.var()-1)<.04
# All six panels share the same amplitude scale, derived only from measured endpoints.
limit=float(np.percentile(np.abs(np.stack([X,Y,P])),99.5))
assert limit>0
np.testing.assert_allclose(r, X-Y, rtol=0, atol=0)
residual_limit=float(np.percentile(np.abs(r),99.5))
assert residual_limit>0

W,H=15.8,10.7
fig.set_size_inches(W,H); ax.set_xlim(0,W); ax.set_ylim(0,H)
image_axes=[]
def wave(x0,y0,w,h,field,edge=LINE,vmax=None):
    a=fig.add_axes([x0/W,y0/H,w/W,h/H])
    a.imshow(field.T,cmap='RdBu_r',vmin=-(vmax or limit),vmax=vmax or limit,
             interpolation='nearest',origin='upper',aspect='auto',extent=(79.5,127.5,2.25,1.25))
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_edgecolor(edge); s.set_linewidth(.8)
    image_axes.append(a)

text(.68,10.25,'ResShift：正向残差转移与反向去噪',23,font=CNB)
text(.78,9.62,'正向过程',16,TEAL,font=CNB)
text(3.0,9.62,'从纯净目标出发，逐步转移残差并加入高斯扰动',12,TEAL)
cols=[.95,4.75,8.55,12.35]
for x0,field,label in zip(cols,[Y,states[3],states[9],states[15]],
                          [r'$x_0=Y$',r'$x_3$',r'$x_9$',r'$x_{15}$']):
    text(x0+1.20,9.22,label,19,ha='center')
    wave(x0,6.85,2.40,2.10,field)
for x0,x1 in zip(cols[:-1],cols[1:]):
    arrow([(x0+2.46,7.90),(x1-.06,7.90)],TEAL,1.3)
text(2.15,6.58,'合成无噪声波场（监督目标）',11,AMBER,'center')
# The exact same local residual feeds each displayed forward state.
wave(1.40,4.95,1.50,1.50*2.10/2.40,r,vmax=residual_limit)
text(2.15,4.72,r'局部残差 $r=X-Y$',11.5,ha='center')
line([(2.90,5.35),(13.55,5.35)],INK,1.0)
for x0,timestep in [(5.95,3),(9.75,9),(13.55,15)]:
    line([(x0,5.35),(x0,5.70)],INK,.95)
    text(x0,5.88,r'$\otimes$',21,ha='center')
    text(x0+.27,5.88,rf'$\eta_{{{timestep}}}$',16)
    arrow([(x0,6.08),(x0,6.80)],INK,1.0,head=10)
text(8.0,5.03,'按转移进度加权残差',10.5,MUTED,'center')
line([(.68,4.43),(15.08,4.43)],LINE,.8)

text(.78,4.10,'反向过程',16,AMBER,font=CNB)
text(3.0,4.10,'含噪输入 → 加噪初始化 → 15 步反向采样 → 去噪输出',12,AMBER)
prior=X+cfg['kappa']*np.sqrt(eta[-1])*rng.standard_normal(X.shape)
assert prior.shape==X.shape and np.isfinite(prior).all()
wave(cols[0],1.35,2.40,2.10,X,'#91bec3')
text(2.15,3.74,r'输入：含噪波场 $X$',14,TEAL,'center',font=CNB)
text(2.15,1.07,'全程作为网络条件',10.5,TEAL,'center')
wave(cols[1],1.35,2.40,2.10,prior)
text(5.95,3.74,r'$x_T=X+\kappa\sqrt{\eta_T}\,\epsilon$',16,ha='center')
text(5.95,1.07,'以输入 X 为中心的初始状态',10.5,MUTED,'center')
box(cols[2],1.35,2.40,2.10,LIGHT,LINE,r=.05)
text(9.75,3.74,'条件反向采样',14,AMBER,'center',font=CNB)
text(9.75,2.91,'Swin U-Net',15,ha='center',font=ENB)
text(9.75,2.37,r'$(\widetilde{x}_t,X,t)\ \rightarrow\ \hat{x}_0$',16,ha='center')
text(9.75,1.80,'迭代 15 步，更新扩散状态',10.8,MUTED,'center')
wave(cols[3],1.35,2.40,2.10,P,'#c99169')
text(13.55,3.74,r'输出：去噪波场 $\hat{Y}$',14,AMBER,'center',font=CNB)
text(13.55,1.07,'实际 15 步采样结果',10.5,AMBER,'center')
for x0,x1 in zip(cols[:-1],cols[1:]):
    arrow([(x0+2.46,2.40),(x1-.06,2.40)],AMBER,1.5)
text(4.05,2.68,'加噪',10.5,MUTED,'center')
text(7.90,.47,r'$x_t=Y+\eta_t\,r+\kappa\sqrt{\eta_t}\,\epsilon,\qquad r=X-Y,\quad\epsilon\sim\mathcal{N}(0,I)$',21,ha='center')
fig.canvas.draw(); renderer=fig.canvas.get_renderer()
for obj in texts:
    b=obj.get_window_extent(renderer)
    assert b.x0>=0 and b.y0>=0 and b.x1<=fig.bbox.x1 and b.y1<=fig.bbox.y1,obj.get_text()
for i,a in enumerate(texts):
    for b in texts[i+1:]:
        assert not a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)),(a.get_text(),b.get_text())
with output.open('xb') as file:
    fig.savefig(file,format='png',dpi=260,facecolor='white')
plt.close(fig)
print(output)
