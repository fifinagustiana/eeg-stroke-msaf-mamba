import re, json, time, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pywt
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, precision_recall_fscore_support)

# ---------------- CONFIG ----------------
DATA_DIR = "DATASET_STROKE"
OUT = Path("outputs")
SEED, FS, EPOCHS, BATCH = 42, 128, 100, 32
LR, WEIGHT_DECAY, PATIENCE = 1e-3, 1e-4, 20
N_SAMPLES, N_CHANNELS = 640, 14
CHANNELS = ["AF3","F7","F3","FC5","T7","P7","O1","O2","P8","T8","FC6","F4","F8","AF4"]
FOLDERS = {"NoStroke":"normal","MinorStroke":"minor","ModerateStroke":"moderate"}
LABELS = {"normal":0,"minor":1,"moderate":2}
CLASSES = ["NoStroke","MinorStroke","ModerateStroke"]
BANDS = ["Delta","Theta","Mu","Beta"]
DILATIONS = (1,3,5)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for d in ["models","plots","reports","splits"]:
    (OUT/d).mkdir(parents=True, exist_ok=True)

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
seed_everything()

# ---------------- LOAD CSV ----------------
def load_dataset():
    xs, ys, subjects, names = [], [], [], []
    for folder, cls in FOLDERS.items():
        root = Path(DATA_DIR)/folder
        if not root.exists(): raise FileNotFoundError(root.resolve())
        pat = re.compile(rf"^dataLatih_{cls}_(\d+)_(\d+)\.csv$", re.I)
        for f in sorted(root.glob("*.csv")):
            m = pat.match(f.name)
            if not m: raise ValueError(f"Unexpected filename: {f.name}")
            sid, seg = m.groups()
            df = pd.read_csv(f).apply(pd.to_numeric, errors="raise")
            a = df.to_numpy(np.float32)
            if a.shape != (N_SAMPLES,N_CHANNELS):
                raise ValueError(f"{f.name}: expected {(N_SAMPLES,N_CHANNELS)}, got {a.shape}")
            if not np.isfinite(a).all(): raise ValueError(f"NaN/Inf: {f}")
            xs.append(a); ys.append(LABELS[cls])
            subjects.append(f"{cls}_{sid}"); names.append(f.name)
    X=np.stack(xs); y=np.asarray(ys,np.int64); subjects=np.asarray(subjects)
    print("Dataset:",X.shape,"subjects:",len(np.unique(subjects)))
    for c,l in LABELS.items():
        m=y==l; print(c, "segments",m.sum(),"subjects",len(np.unique(subjects[m])))
    return X,y,subjects

# ---------------- SUBJECT-WISE SPLIT ----------------
def split_subjects(y, subjects):
    tab=pd.DataFrame({"subject":subjects,"label":y})
    if not (tab.groupby("subject").label.nunique()==1).all():
        raise ValueError("A subject ID has multiple labels.")
    tab=tab.drop_duplicates("subject")
    manifest=Path("split_manifest.csv")
    if manifest.exists():
        m=pd.read_csv(manifest)
        if not {"subject","split"}.issubset(m.columns): raise ValueError("Manifest needs subject,split")
        mp=dict(zip(m.subject.astype(str),m.split.astype(str).str.lower()))
        if set(mp)!=set(tab.subject): raise ValueError("Manifest IDs do not match dataset subjects.")
        groups={k:np.array([s for s,v in mp.items() if v in vals]) for k,vals in
                {"train":["train"],"val":["val","validation"],"test":["test"]}.items()}
    else:
        tr,tmp=train_test_split(tab.subject.values,test_size=.2,random_state=SEED,
                                stratify=tab.label.values)
        tt=tab[tab.subject.isin(tmp)]
        va,te=train_test_split(tt.subject.values,test_size=.5,random_state=SEED,
                               stratify=tt.label.values)
        groups={"train":tr,"val":va,"test":te}
    ids={k:np.where(np.isin(subjects,v))[0] for k,v in groups.items()}
    assert set(groups["train"]).isdisjoint(groups["val"])
    assert set(groups["train"]).isdisjoint(groups["test"])
    assert set(groups["val"]).isdisjoint(groups["test"])
    for k in ids: print(k,len(groups[k]),"subjects",len(ids[k]),"segments")
    pd.DataFrame([{"subject":s,"split":k} for k,v in groups.items() for s in v]).to_csv(
        OUT/"splits"/"split_manifest_used.csv",index=False)
    expected=((72,9,9),(1740,217,218))
    actual=(tuple(len(groups[k]) for k in ["train","val","test"]),
            tuple(len(ids[k]) for k in ["train","val","test"]))
    if actual!=expected: warnings.warn(f"Split counts {actual}; paper target {expected}. Use original manifest to reproduce exact split.")
    return ids

# ---------------- TRAIN-ONLY SCALING + DWT ----------------
def scale_splits(X, ids):
    scaler=StandardScaler().fit(X[ids["train"]].reshape(-1,N_CHANNELS))
    result={}
    for k,ix in ids.items():
        z=scaler.transform(X[ix].reshape(-1,N_CHANNELS)).reshape(-1,N_SAMPLES,N_CHANNELS)
        result[k]=z.transpose(0,2,1).astype(np.float32) # N,C,T
    np.savez(OUT/"reports"/"scaler.npz",mean=scaler.mean_,scale=scaler.scale_)
    return result

def dwt_one(x):
    # db4 level 5; dyadic reconstruction approximations at Fs=128 Hz:
    # Delta=A5+D5 (0-4), Theta=D4 (4-8), Mu=D3 (8-16), Beta=D2 (16-32).
    c=pywt.wavedec(x,"db4",level=5,mode="symmetric")
    keep={"Delta":[0,1],"Theta":[2],"Mu":[3],"Beta":[4]}
    out=[]
    for b in BANDS:
        cc=[v.copy() if i in keep[b] else np.zeros_like(v) for i,v in enumerate(c)]
        out.append(pywt.waverec(cc,"db4",mode="symmetric")[:len(x)])
    return np.asarray(out,np.float32)

def make_bands(X):
    # X=(N,C,T), output=(N,4,C,T)
    z=np.empty((len(X),4,X.shape[1],X.shape[2]),np.float32)
    for i in range(len(X)):
        for ch in range(X.shape[1]): z[i,:,ch,:]=dwt_one(X[i,ch])
    return z

class EEGDS(Dataset):
    def __init__(self,x,y):
        self.x=torch.tensor(x,dtype=torch.float32); self.y=torch.tensor(y,dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.x[i],self.y[i]

def loaders(x,y,bs=BATCH):
    return DataLoader(EEGDS(x["train"],y["train"]),bs,shuffle=True), \
           DataLoader(EEGDS(x["val"],y["val"]),bs), \
           DataLoader(EEGDS(x["test"],y["test"]),bs)

# ---------------- MODELS ----------------
class MSAF(nn.Module):
    def __init__(self,inc,out=64):
        super().__init__()
        self.branches=nn.ModuleList([nn.Sequential(
            nn.Conv1d(inc,out,3,padding=d,dilation=d,bias=False),
            nn.BatchNorm1d(out),nn.GELU()) for d in DILATIONS])
        self.fuse=nn.Conv1d(out*len(DILATIONS),out,1)
        self.att=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(out,out//4,1),
            nn.GELU(),nn.Conv1d(out//4,out,1),nn.Sigmoid())
        self.norm=nn.BatchNorm1d(out)
    def forward(self,x):
        z=self.fuse(torch.cat([b(x) for b in self.branches],1))
        return self.norm(z*self.att(z))

class Temporal(nn.Module):
    def __init__(self,kind="mamba",d=192,layers=2,drop=.3):
        super().__init__()
        if kind=="mamba":
            try: from mamba_ssm import Mamba
            except Exception as e:
                raise ImportError("Install a compatible official mamba-ssm build; this script will not fake Mamba.") from e
            self.blocks=nn.ModuleList([Mamba(d_model=d,d_state=16,d_conv=4,expand=2) for _ in range(layers)])
            self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.kind="mamba"
        else:
            enc=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=4*d,
                dropout=drop,batch_first=True,activation="gelu",norm_first=True)
            self.net=nn.TransformerEncoder(enc,num_layers=layers); self.kind="transformer"
        self.drop=nn.Dropout(drop)
    def forward(self,x):
        if self.kind=="transformer": return self.net(x)
        for b,n in zip(self.blocks,self.norms): x=x+self.drop(b(n(x)))
        return x

class Classifier(nn.Module):
    # modes: msaf_mamba, msaf_transformer, msaf_only, mamba_only
    def __init__(self,n_bands,mode):
        super().__init__(); self.mode=mode; inc=n_bands*N_CHANNELS
        if mode!="mamba_only":
            self.msaf=MSAF(inc); dim=64
        else: self.msaf=None; dim=inc
        self.proj=nn.Linear(dim,192); self.drop=nn.Dropout(.3)
        if mode in ("msaf_mamba","mamba_only"): self.temporal=Temporal("mamba")
        elif mode=="msaf_transformer": self.temporal=Temporal("transformer")
        else: self.temporal=None
        self.head=nn.Linear(192,3)
    def forward(self,x):
        b,nb,nc,t=x.shape; x=x.reshape(b,nb*nc,t)
        if self.msaf is not None: x=self.msaf(x)
        x=self.drop(self.proj(x.transpose(1,2)))
        if self.temporal is not None: x=self.temporal(x)
        return self.head(x.mean(1))

def optimizer(name,model):
    cls={"adam":torch.optim.Adam,"adamax":torch.optim.Adamax,
         "nadam":torch.optim.NAdam,"rmsprop":torch.optim.RMSprop}[name]
    return cls(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)

# ---------------- TRAIN / EVALUATE ----------------
def epoch(model,dl,opt=None):
    train=opt is not None; model.train(train); lossfn=nn.CrossEntropyLoss()
    loss_sum=0; yt=[]; yp=[]
    for x,y in dl:
        x=x.to(DEVICE); y=y.to(DEVICE)
        if train: opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits=model(x); loss=lossfn(logits,y)
            if train:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        loss_sum+=loss.item()*len(y); yt.extend(y.cpu().numpy()); yp.extend(logits.argmax(1).detach().cpu().numpy())
    return loss_sum/len(dl.dataset),accuracy_score(yt,yp),np.array(yt),np.array(yp)

def plot_curves(hist,name):
    for metric in ["acc","loss"]:
        fig,ax=plt.subplots(figsize=(7,5))
        ax.plot(hist["train_"+metric],label="Training")
        ax.plot(hist["val_"+metric],label="Validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(metric); ax.set_title(name+" "+metric)
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(OUT/"plots"/f"{name}_{metric}.png",dpi=250); plt.close(fig)

def fit(model,tr,va,name,optname="adam"):
    model.to(DEVICE); opt=optimizer(optname,model); best=float("inf"); state=None
    hist={k:[] for k in ["train_acc","val_acc","train_loss","val_loss"]}
    start=time.perf_counter(); wait=0; best_epoch=0
    for ep in range(EPOCHS):
        tl,ta,_,_=epoch(model,tr,opt); vl,vacc,_,_=epoch(model,va)
        for k,v in zip(hist,[ta,vacc,tl,vl]): hist[k].append(v)
        print(f"{name} epoch {ep+1:03d}: train={ta:.4f} val={vacc:.4f} val_loss={vl:.4f}")
        if vl<best:
            best=vl; best_epoch=ep+1; wait=0
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: wait+=1
        if wait>=PATIENCE: break
    elapsed=time.perf_counter()-start
    if state: model.load_state_dict(state)
    torch.save({"state":model.state_dict(),"best_epoch":best_epoch},OUT/"models"/f"{name}.pt")
    pd.DataFrame(hist).to_csv(OUT/"reports"/f"{name}_history.csv",index=False)
    plot_curves(hist,name)
    return model,hist,{"best_epoch":best_epoch,"best_val_loss":best,
        "best_val_accuracy":max(hist["val_acc"]),"training_time_sec":elapsed,
        "parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}

def test_report(model,dl,name):
    loss,acc,yt,yp=epoch(model,dl)
    report=classification_report(yt,yp,labels=[0,1,2],target_names=CLASSES,digits=4,zero_division=0)
    print("\n",name,"\n",report,"test accuracy",acc)
    (OUT/"reports"/f"{name}_classification_report.txt").write_text(report)
    cm=confusion_matrix(yt,yp,labels=[0,1,2])
    fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm); fig.colorbar(im,ax=ax)
    ax.set_xticks(range(3),CLASSES,rotation=20); ax.set_yticks(range(3),CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(name+" Confusion Matrix")
    for i in range(3):
        for j in range(3): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    fig.tight_layout(); fig.savefig(OUT/"plots"/f"{name}_confusion_matrix.png",dpi=300); plt.close(fig)
    p,r,f,s=precision_recall_fscore_support(yt,yp,labels=[0,1,2],zero_division=0)
    row={"experiment":name,"test_accuracy":acc,"test_loss":loss}
    for i,c in enumerate(CLASSES):
        row.update({c+"_precision":p[i],c+"_recall":r[i],c+"_f1":f[i],c+"_support":s[i]})
    return row

def choose_bands(B, names):
    return B[:,[BANDS.index(n) for n in names],:,:]

def run_exp(data,labels,bands,mode,name,optname="adam",do_test=True):
    x={k:choose_bands(data[k],bands) for k in data}
    tr,va,te=loaders(x,labels)
    model=Classifier(len(bands),mode)
    model,history,info=fit(model,tr,va,name,optname)
    row={"experiment":name,"bands":"+".join(bands),"mode":mode,"optimizer":optname,**info}
    if do_test: row.update(test_report(model,te,name))
    return row

def main():
    print("Device:",DEVICE)
    X,y,subjects=load_dataset()
    ids=split_subjects(y,subjects)
    scaled=scale_splits(X,ids)
    raw_labels={k:y[ix] for k,ix in ids.items()}
    print("DWT decomposition...")
    data={k:make_bands(v) for k,v in scaled.items()}

    results=[]
   
    configs=[["Delta"],["Theta"],["Mu"],["Beta"],["Delta","Theta"],
             ["Mu","Beta"],["Delta","Theta","Mu","Beta"]]
    freq=[]
    for bs in configs:
        name="freq_"+"_".join(bs).lower()
        row=run_exp(data,raw_labels,bs,"msaf_mamba",name,do_test=True)
        freq.append(row)
    pd.DataFrame(freq).to_csv(OUT/"reports"/"frequency_results.csv",index=False)

    
    optrows=[]
    allb=BANDS
    for optname in ["adam","adamax","nadam","rmsprop"]:
        name="optimizer_"+optname
        row=run_exp(data,raw_labels,allb,"msaf_mamba",name,optname,do_test=False)
        optrows.append(row)
    pd.DataFrame(optrows).to_csv(OUT/"reports"/"optimizer_results.csv",index=False)

   
    ab=[]
    for mode in ["msaf_only","mamba_only","msaf_mamba"]:
        name="ablation_"+mode
        ab.append(run_exp(data,raw_labels,allb,mode,name,do_test=True))
    pd.DataFrame(ab).to_csv(OUT/"reports"/"ablation_results.csv",index=False)

   
    base=[]
    for mode in ["msaf_transformer","msaf_mamba"]:
        name="baseline_"+mode
        base.append(run_exp(data,raw_labels,allb,mode,name,"adam",do_test=True))
    pd.DataFrame(base).to_csv(OUT/"reports"/"transformer_vs_mamba.csv",index=False)

    
    final=run_exp(data,raw_labels,allb,"msaf_mamba","final_msaf_mamba","adam",do_test=True)
    pd.DataFrame([final]).to_csv(OUT/"reports"/"final_results.csv",index=False)
    print("\nFinished. Outputs saved in:",OUT.resolve())

if __name__=="__main__":
    main()
