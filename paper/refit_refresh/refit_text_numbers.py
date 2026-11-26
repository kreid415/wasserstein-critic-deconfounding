"""Numbers for the refit-refresh text, recomputed from paper/figure_data/metric_scores.csv (one row per fit and seed).

Independent of paper/tools/refit_compare.py and claims_compare.py; the two agree on every quantity they share (checked 2026-11-26).
Rule a: biology = mean of the metrics that exist; rule b: the two isolated-label metrics are left out for every task.
Selection score S = 0.4 x batch + 0.6 x biology (seed means). Tuned strength = fitted strength above 0 with the highest S.
Usage: python paper/refit_refresh/refit_text_numbers.py paper/figure_data paper/refit_refresh   (writes text_numbers_a.json, text_numbers_b.json)
"""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
BATCH=["ASW_label/batch","PCR_batch","graph_conn","kBET","iLISI"]
BIO=["NMI_cluster/label","ARI_cluster/label","ASW_label","cell_cycle_conservation","isolated_label_F1","isolated_label_silhouette","cLISI","trajectory"]
ISO=["isolated_label_F1","isolated_label_silhouette"]
PEN=["discriminator","reference","pooled","barycenter","mmd","sinkhorn"]
REAL=["pancreas","lung","immune","atac_small","atac_large","immune_hum_mou"]
TOOLS={"scvi-tools adversary":("scvi_adv",10),"Harmony 50":("harmony",50),"Harmony 10":("harmony",10),"Scanorama 100":("scanorama",100),
       "Scanorama 10":("scanorama",10),"sysVI 10":("sysvi",10),"PCA 50":("pca",50),"PCA 10":("pca",10),"scANVI":("scanvi",10)}
def prep(m, rule):
    m=m.copy(); bio=[b for b in BIO if not (rule=="b" and b in ISO)]
    m["B"]=m[BATCH].mean(axis=1); m["C"]=m[bio].mean(axis=1,skipna=True); m["S"]=0.4*m["B"]+0.6*m["C"]; return m
def agg(m):
    return m.groupby(["task","arm","lam","n_latent","cond"]).agg(B=("B","mean"),C=("C","mean"),S=("S","mean"),Ssd=("S","std")).reset_index()
def ref(a,task,cond=1):
    return a[(a.task==task)&(a.arm=="none")&(a.cond==cond)&(a.lam==0)&(a.n_latent==10)].iloc[0]
def tuned(a,arm,task,cond):
    d=a[(a.task==task)&(a.arm==arm)&(a.cond==cond)&(a.n_latent==10)&(a.lam>0)]; return d.loc[d.S.idxmax()]
def best_tool(a,arm,nl,task):
    d=a[(a.task==task)&(a.arm==arm)&(a.n_latent==nl)]; return d.loc[d.S.idxmax()] if len(d)>1 else d.iloc[0]
def compute(path, rule):
    m=pd.read_csv(path); a=agg(prep(m,rule)); E={}
    def penrows(cond):
        rows=[]
        for task in REAL:
            r1=ref(a,task,1)
            for p in PEN:
                t=tuned(a,p,task,cond)
                rows.append(dict(task=task,pen=p,lam=t.lam,S=t.S,Ssd=t.Ssd,B=t.B,C=t.C,gain=t.S-r1.S,se=np.sqrt(t.Ssd**2/3+r1.Ssd**2/3),dB=t.B-r1.B,dC=t.C-r1.C))
        return pd.DataFrame(rows)
    G=penrows(1); U=penrows(0)
    E["n_above"]=int((G.gain>0).sum()); E["med_gain"]=G.gain.median(); E["min_gain"]=G.gain.min(); E["max_gain"]=G.gain.max()
    E["n_gt2se"]=int((G.gain>2*G.se).sum()); E["n_lt2se"]=int((G.gain<-2*G.se).sum()); E["med_se"]=G.se.median()
    E["not_above"]=G[G.gain<=0][["task","pen"]].values.tolist()
    E["task_med_gain"]=G.groupby("task").gain.median().round(3).to_dict()
    E["tasks_all_above"]=[t for t,d in G.groupby("task") if (d.gain>0).all()]
    E["pen_tasks_above"]={p:int((d.gain>0).sum()) for p,d in G.groupby("pen")}
    prs=[]
    for task in REAL:
        d=G[G.task==task].set_index("pen")
        for p,q in itertools.combinations(PEN,2):
            diff=d.loc[p,"S"]-d.loc[q,"S"]; se=np.sqrt(d.loc[p,"Ssd"]**2/3+d.loc[q,"Ssd"]**2/3)
            prs.append(dict(task=task,p=p,q=q,diff=diff,se=se,beyond=abs(diff)>2*se))
    P=pd.DataFrame(prs); Pb=P[P.beyond]
    E["pairs_within"]=int((~P.beyond).sum()); E["pairs_beyond"]=int(P.beyond.sum()); E["pairs_beyond_by_task"]=Pb.groupby("task").size().to_dict()
    E["med_se_diff"]=P.se.median()
    E["beyond_other_tasks_abs"]=sorted(Pb[Pb.task!="atac_small"]["diff"].abs().round(4).tolist())
    E["small_atac_beyond"]=[(r.p,r.q,round(r["diff"],4)) for _,r in Pb[Pb.task=="atac_small"].iterrows()]
    E["n_beyond_lt_0.01"]=int((Pb["diff"].abs()<0.01).sum())
    E["n_dB_pos"]=int((G.dB>0).sum()); E["med_dB"]=G.dB.median(); E["med_dC"]=G.dC.median(); E["n_dC_within02"]=int((G.dC.abs()<=0.02).sum())
    E["task_med_dB"]=G.groupby("task").dB.median().round(3).to_dict(); E["task_med_dC"]=G.groupby("task").dC.median().round(3).to_dict()
    E["loss_gt05"]=G[G.dC<-0.05][["task","pen","lam"]].values.tolist()
    E["unc_n_above"]=int((U.gain>0).sum()); E["unc_med"]=U.gain.median(); E["unc_above"]=U[U.gain>0][["task","pen","gain"]].values.tolist()
    E["unc_scvi_above_tasks"]=[t for t in REAL if ref(a,t,0).S>ref(a,t,1).S]
    TT={}
    for k,(arm,nl) in TOOLS.items():
        TT[k]=pd.DataFrame([dict(task=t,gain=(b:=best_tool(a,arm,nl,t)).S-ref(a,t,1).S,dB=b.B-ref(a,t,1).B,dC=b.C-ref(a,t,1).C) for t in REAL])
    E["tool_tasks_above"]={k:int((v.gain>0).sum()) for k,v in TT.items()}
    E["tool_above_tasks"]={k:v[v.gain>0].task.tolist() for k,v in TT.items()}
    E["tool_med_dB"]={k:round(v.dB.median(),3) for k,v in TT.items()}; E["tool_med_dC"]={k:round(v.dC.median(),3) for k,v in TT.items()}
    E["sysvi_pancreas_gain"]=TT["sysVI 10"].set_index("task").loc["pancreas","gain"]; E["best_pen_pancreas_gain"]=G[G.task=="pancreas"].gain.max()
    hb={p:[] for p in PEN}; biochg={p:[] for p in PEN[:3]}; E["strong_reach"]={}
    for task in REAL:
        r1=ref(a,task,1); mx={}
        for p in PEN:
            d=a[(a.task==task)&(a.arm==p)&(a.cond==1)&(a.n_latent==10)&(a.lam>0)]; mx[p]=d.B.max(); hb[p].append(mx[p]-r1.B)
        lvl=min(mx[p] for p in PEN[:3])
        for p in PEN[:3]:
            d=a[(a.task==task)&(a.arm==p)&(a.cond==1)&(a.n_latent==10)&(a.lam>0)&(a.B>=lvl-1e-12)]; biochg[p].append(d.C.max()-r1.C)
        E["strong_reach"][task]=[p for p in PEN[3:] if mx[p]>=lvl-1e-12]
    E["strong_med_batch"]={p:round(float(np.median(v)),3) for p,v in hb.items()}
    E["strong_med_bio"]={p:round(float(np.median(v)),3) for p,v in biochg.items()}
    least={p:0 for p in biochg}
    for i in range(6):
        vals={p:biochg[p][i] for p in biochg}; least[max(vals,key=vals.get)]+=1
    E["strong_least_tasks"]=least
    E["G"]=G; E["U"]=U; E["P"]=P; E["TT"]=TT
    return E


def strong_seed_drop(path, rule="a"):
    """Leave-one-seed-out reading of the strong-setting comparison (sweep seeds 100-102)."""
    mm=prep(pd.read_csv(path),rule); out={}
    def reading(d):
        a=agg(d); res={}
        for task in REAL:
            r1=ref(a,task,1); mx={}
            for p in PEN[:3]:
                x=a[(a.task==task)&(a.arm==p)&(a.cond==1)&(a.n_latent==10)&(a.lam>0)]; mx[p]=x.B.max()
            lvl=min(mx.values())
            for p in PEN[:3]:
                x=a[(a.task==task)&(a.arm==p)&(a.cond==1)&(a.n_latent==10)&(a.lam>0)&(a.B>=lvl-1e-12)]
                k=x.loc[x.C.idxmax()]; res[(task,p)]=(float(k.lam),float(k.C-r1.C))
        return res
    base=reading(mm)
    for ds in (100,101,102):
        r=reading(mm[mm.seed!=ds])
        med={p:round(float(np.median([r[(t,p)][1] for t in REAL])),3) for p in PEN[:3]}
        least={p:0 for p in PEN[:3]}
        for t in REAL:
            v={p:r[(t,p)][1] for p in PEN[:3]}; least[max(v,key=v.get)]+=1
        out[f"drop_seed_{ds}"]={"median_biology_change":med,"tasks_least_biology_lost":least,
            "readings_with_different_strength":[[t,p,base[(t,p)][0],r[(t,p)][0]] for (t,p) in base if base[(t,p)][0]!=r[(t,p)][0]]}
    return out

def scaling_by_task(rescaled_csv):
    rc=pd.read_csv(rescaled_csv); x=rc[rc.method.isin(PEN)]
    return {t:{"penalties_above_unscaled":int((d.S_gap>0).sum()),"penalties_above_scaled":int((d.S_scaled_gap>0).sum())} for t,d in x.groupby("task")}


def note6(path, rule="a"):
    """Supplementary Note 6: lowest biology score over fitted strengths, per task and decoder."""
    a=agg(prep(pd.read_csv(path),rule)); rows=[]
    for task in REAL:
        for cond in (1,0):
            d=a[(a.task==task)&(a.cond==cond)&(a.n_latent==10)&(a.arm.isin(PEN))&(a.lam>0)]
            mins=d.groupby("arm").C.min()
            rows.append({"task":task,"cond":cond,"lowest_penalty":mins.idxmin(),"lowest_biology":float(mins.min()),"barycenter_lowest_biology":float(mins["barycenter"])})
    b=a[(a.task=="lung")&(a.cond==1)&(a.arm=="barycenter")&(a.n_latent==10)].sort_values("lam").iloc[-1]; r0=ref(a,"lung",1)
    return {"pairs":rows,"barycenter_lowest_in_pairs":sum(r["lowest_penalty"]=="barycenter" for r in rows),
            "barycenter_lowest_range":[min(r["barycenter_lowest_biology"] for r in rows),max(r["barycenter_lowest_biology"] for r in rows)],
            "lung_conditioned_barycenter_strongest":{"lam":float(b.lam),"B":float(b.B),"C":float(b.C),"scvi_B":float(r0.B),"scvi_C":float(r0.C)}}

def _clean(o):
    if isinstance(o,dict): return {str(k):_clean(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_clean(v) for v in o]
    if isinstance(o,(np.floating,float)): return round(float(o),5)
    if isinstance(o,(np.integer,)): return int(o)
    return o

if __name__=="__main__":
    import json, sys
    from pathlib import Path
    fd=Path(sys.argv[1]); out=Path(sys.argv[2])
    for rule in ("a","b"):
        E=compute(fd/"metric_scores.csv",rule)
        for k in ("G","U","P","TT"): E.pop(k)
        E["strong_seed_drop"]=strong_seed_drop(fd/"metric_scores.csv",rule)
        E["note6"]=note6(fd/"metric_scores.csv",rule)
        E["scaling_by_task"]=scaling_by_task(fd/("rescaled_score_check.csv" if rule=="a" else "../figure_data_ruleb/rescaled_score_check.csv"))
        (out/f"text_numbers_{rule}.json").write_text(json.dumps(_clean(E),indent=1,sort_keys=True)+"\n")
