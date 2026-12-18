"""Render a ranked comparison from the archived panel or the membership replay."""
from pathlib import Path
import argparse
import pandas as pd


def label(name):
    family,*args=name.split("_")
    family={"kmeans":"K-Means","gmm":"GMM","optics":"OPTICS","hdbscan":"HDBSCAN","dbscan":"DBSCAN"}[family]
    short="  ".join(a.replace("samples","m=").replace("size","s=").replace("eps","\u03b5=").replace("xi","\u03be=") for a in args)
    return family+"  "+short


def chart(data, key, path, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    data=data.sort_values([key,"setting"],ascending=[False,True]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(11,12.8))
    fig.subplots_adjust(left=.31,right=.87,top=.875,bottom=.08)
    ink="#132f46"
    y=range(len(data))
    top=100*data[key].max()
    for i in y:
        if i%2==0:
            ax.axhspan(i-.5,i+.5,xmin=-.48,xmax=1.18,color="#f3f6f8",clip_on=False,zorder=0)
    values=data[key]*100
    color="#006b67"
    ax.barh(y,values,color=color,height=.51,zorder=2)
    ax.text(1.08,-.95,"Eval (%)",transform=ax.get_yaxis_transform(),ha="center",
            color=color,weight="bold",fontsize=10)
    for i,v in enumerate(values):
        ax.text(1.08,i,f"{v:.3f}",transform=ax.get_yaxis_transform(),ha="center",
                va="center",fontsize=10,weight="bold",color=color)
    ax.set_yticks(list(y),[f"{i+1:02}   {label(n)}" for i,n in enumerate(data.setting)])
    ax.set_ylim(len(data)-.5,-.5)
    ax.set_xlim(0,top*1.04)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelcolor=ink)
    ax.grid(axis="x",color="#dce3ea",linewidth=.6,zorder=.5)
    ax.set_xlabel("Adjusted Eval (%)",color=ink,labelpad=7)
    fig.text(.05,.963,"Clustering models ranked by adjusted Eval",weight="bold",color=ink,fontsize=18)
    fig.text(.05,.935,subtitle,color=ink,fontsize=10)
    fig.text(.05,.019,"s = minimum cluster size     m = minimum samples     k = groups per side     \u03b5 = radius     \u03be = OPTICS threshold",fontsize=9,color=ink)
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=190,bbox_inches="tight")
    plt.close(fig)


def comparison(data):
    rows=data[data.setting.ne("price_levels") & data["mode"].isin(["filter","guarded"])]
    scores=rows.pivot(index="setting",columns="mode",values="eval_cluster")[["filter","guarded"]]
    if scores.empty or scores.isna().any().any():
        raise ValueError("Each setting requires both Filter and Guarded Eval")
    scores=(100*scores).reset_index().sort_values(["guarded","setting"],ascending=[False,True])
    scores["change_pp"]=scores.guarded-scores["filter"]
    scores.insert(0,"rank",range(1,len(scores)+1))
    return scores


def paired_chart(scores,path,subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ink,blue,green="#152f46","#527ba7","#007064"
    fig,ax=plt.subplots(figsize=(12,14))
    fig.subplots_adjust(left=.285,right=.725,top=.895,bottom=.075)
    y=np.arange(len(scores))
    for i in y[::2]:
        ax.axhspan(i-.5,i+.5,xmin=-.60,xmax=1.55,color="#f1f5f8",clip_on=False,zorder=0)
    for key,title,color,x,offset in [("filter","Filter",blue,1.10,-.16),
                                     ("guarded","Guarded",green,1.29,.16),
                                     ("change_pp","Δ (pp)",ink,1.48,0)]:
        if offset:
            ax.barh(y+offset,scores[key],height=.256,color=color,label=title,zorder=2)
        ax.text(x,-.95,title,transform=ax.get_yaxis_transform(),ha="center",weight="bold",color=color)
        for i,value in enumerate(scores[key]):
            txt=f"{value:.3f}" if offset else (f"{value:+.3f}" if abs(value)>=.0005 else "0.000")
            ax.text(x,i,txt,transform=ax.get_yaxis_transform(),ha="center",va="center",
                    color=color,fontsize=10,weight="bold" if key=="guarded" else "normal")
    ax.set_yticks(y,[f"{i:02}   {label(n)}" for i,n in zip(scores["rank"],scores.setting)])
    ax.set_ylim(len(y)-.5,-.5)
    ax.set_xlim(0,1.04*scores[["filter","guarded"]].max().max())
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelcolor=ink)
    ax.grid(axis="x",color="#d7e1e8",linewidth=.6)
    ax.set_xlabel("Adjusted Eval (%)",color=ink,labelpad=8)
    fig.text(.035,.966,"Adjusted Eval by clustering configuration",weight="bold",color=ink,fontsize=19)
    fig.text(.035,.941,subtitle,color=ink,fontsize=11)
    fig.text(.035,.918,"Ranked by Guarded Eval    /    Δ = Guarded minus Filter in percentage points",color=ink,fontsize=10)
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.001),frameon=False,ncol=2)
    fig.text(.035,.019,"s = minimum cluster size     m = minimum samples     k = groups per side     ε = radius     ξ = OPTICS threshold",fontsize=9,color=ink)
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=180,bbox_inches="tight")
    plt.close(fig)


def render(path,subtitle):
    data=pd.read_csv(path)
    if "mode" not in data:
        chart(data,"eval_raw",path.parent/"eval_ranking",subtitle+"  /  Raw overlap adjustment")
        return
    scores=comparison(data)
    scores.to_csv(path.parent/"ranking_comparison.csv",index=False)
    paired_chart(scores,path.parent/"ranking_comparison",subtitle)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--subtitle",default="October 2023   /   32 configurations   /   Held-out trading dates")
    args=parser.parse_args()
    render(args.file,args.subtitle)
