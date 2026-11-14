"""Render full-width detached forward and reverse arrows below and above the illustrations."""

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

W,H=15.8,11.55
fig.set_size_inches(W,H); ax.set_xlim(0,W); ax.set_ylim(0,H)
image_axes=[]
def wave(x0,y0,w,h,field,edge=LINE,vmax=None):
    a=fig.add_axes([x0/W,y0/H,w/W,h/H])
    a.imshow(field.T,cmap='RdBu_r',vmin=-(vmax or limit),vmax=vmax or limit,
             interpolation='nearest',origin='upper',aspect='auto',extent=(79.5,127.5,2.25,1.25))
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_edgecolor(edge); s.set_linewidth(.8)
    image_axes.append(a)

text(.68,11.10,'ResShift：残差转移去噪',23,font=CNB)
text(7.965,10.58,'反向：以输入 X 为条件，逐步恢复纯净波场',12.5,AMBER,'center')
arrow([(15.03,10.30),(.90,10.30)],AMBER,1.5)
arrow([(.90,1.88),(15.03,1.88)],TEAL,1.3)
text(7.965,2.16,'正向：逐步转移残差，并加入高斯扰动',12,TEAL,'center')
positions=[.90,3.68,6.46,9.24]
for x0,field,label in zip(positions,[Y,states[3],states[9],states[15]],
                          [r'$x_0=Y$',r'$x_3$',r'$x_9$',r'$x_{15}$']):
    text(x0+1.11,6.80,label,19,ha='center',bbox=dict(facecolor='white',edgecolor='none',pad=1.2))
    wave(x0,4.62,2.22,1.95,field)
for x0 in (3.40,6.18,8.96): text(x0,5.58,r'$\cdots$',21,MUTED,'center')
text(2.01,4.38,'合成的无噪声波场',11.5,AMBER,'center')
text(2.01,4.10,'训练时用作监督目标',10.5,MUTED,'center')
text(13.92,6.80,r'输入：含噪波场 $X$',14.5,TEAL,'center',font=CNB)
wave(12.81,4.62,2.22,1.95,X)
arrow([(12.77,5.58),(11.54,5.58)],AMBER,1.2,head=10)
text(12.14,5.88,'加噪初始化',9.5,AMBER,'center')
# The input remains the condition throughout the displayed recovery path.

# Only a dashed correspondence links x3 to the prediction; direction arrows stay detached.
wave(3.68,7.30,2.22,1.95,P,'#c99169')
line([(4.79,7.26),(4.79,6.61)],AMBER,.95,'--')

text(4.79,9.55,r'输出：去噪结果 $\hat{Y}$',14.5,AMBER,'center',font=CNB)


# The residual supplies the weighted mean shift; it is not the prediction error.
wave(13.07,2.95,1.70,1.70*1.95/2.22,r,vmax=residual_limit)
text(13.92,2.71,r'残差 $r=X-Y$',12,ha='center')
text(13.92,2.46,'局部背景噪声',9.2,MUTED,'center')
line([(4.79,3.40),(13.07,3.40)],INK,1.0)
for x0,timestep in [(4.79,3),(7.57,9),(10.35,15)]:
    line([(x0,3.40),(x0,3.68)],INK,.95)
    text(x0,3.83,r'$\otimes$',21,ha='center')
    text(x0+.27,3.83,rf'$\eta_{{{timestep}}}$',16)
    arrow([(x0,4.02),(x0,4.58)],INK,1.0,head=10)
text(8.0,3.12,'按转移进度加权残差',10.5,MUTED,'center')
# Process arrows are independent of the images and residual injection lines.



text(8.0,.69,r'$x_t=Y+\eta_t\,r+\kappa\sqrt{\eta_t}\,\epsilon,\qquad r=X-Y,\quad\epsilon\sim\mathcal{N}(0,I)$',22,ha='center')
text(8.0,.23,r'$\eta_t$：转移进度     $\kappa$：高斯扰动强度',11.3,MUTED,'center')
# The process arrows span the exact image-group bounds and stay outside every image.
np.testing.assert_allclose([min(a.get_position().x0*W for a in image_axes),
                            max(a.get_position().x1*W for a in image_axes)], [.90,15.03])
assert 1.88 < min(a.get_position().y0*H for a in image_axes)
assert 10.30 > max(a.get_position().y1*H for a in image_axes)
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




