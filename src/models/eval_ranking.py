"""Render a ranked comparison from the archived panel or the membership replay."""
from pathlib import Path
import argparse
import pandas as pd


def label(name):
    family,*args=name.split("_")
    family={"kmeans":"K-Means","gmm":"GMM","optics":"OPTICS","hdbscan":"HDBSCAN","dbscan":"DBSCAN"}[family]
    short="  ".join(a.replace("samples","m=").replace("size","s=").replace("eps","\u03b5=").replace("xi","\u03be=") for a in args)
    return family+"  "+short


def chart(data, columns, path, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.patches import Patch
    data=data.sort_values([columns[-1][0],"setting"],ascending=[False,True]).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(11,12.8))
    fig.subplots_adjust(left=.31,right=.77,top=.875,bottom=.08)
    ink="#132f46"
    y=range(len(data))
    top=100*data.quality.max()
    for i in y:
        if i%2==0:
            ax.axhspan(i-.5,i+.5,xmin=-.65,xmax=1.48,color="#f3f6f8",clip_on=False,zorder=0)
    for j,(key,title,color) in enumerate(columns):
        values=data[key]*100
        if j in (0,len(columns)-1):
            ax.barh(y,values,color=color,height=.49 if not j else .30,zorder=j+1)
        else:
            ax.scatter(values,y,marker="|",s=100,linewidths=2,color=color,zorder=5)
        xpos=1.04+.17*j
        ax.text(xpos,-.95,title,transform=ax.get_yaxis_transform(),ha="center",color=color if j else ink,weight="bold",fontsize=10)
        for i,v in enumerate(values):
            ax.text(xpos,i,f"{v:.2f}",transform=ax.get_yaxis_transform(),ha="center",va="center",
                    fontsize=10,weight="bold" if j==len(columns)-1 else "normal",color=color if j else ink)
    ax.set_yticks(list(y),[f"{i+1:02}   {label(n)}" for i,n in enumerate(data.setting)])
    ax.set_ylim(len(data)-.5,-.5)
    ax.set_xlim(0,top*1.04)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,labelcolor=ink)
    ax.grid(axis="x",color="#dce3ea",linewidth=.6,zorder=.5)
    ax.set_xlabel("Score (percentage points)",color=ink,labelpad=7)
    fig.text(.05,.963,"Liquidity concentration after the overlap penalty",weight="bold",color=ink,fontsize=18)
    fig.text(.05,.935,subtitle,color=ink,fontsize=10)
    fig.legend(handles=[Patch(color=c,label=t) for k,t,c in columns],loc="upper left",
               bbox_to_anchor=(.04,.925),frameon=False,ncol=len(columns))
    fig.text(.05,.019,"s = minimum cluster size     m = minimum samples     k = groups per side     \u03b5 = radius     \u03be = OPTICS threshold",fontsize=9,color=ink)
    for ext in ("png","pdf"):
        fig.savefig(path.with_suffix("."+ext),dpi=190,bbox_inches="tight")
    plt.close(fig)


def render(path,subtitle):
    data=pd.read_csv(path)
    base=[("quality","ELC","#acbfce")]
    if "mode" not in data:
        chart(data,base+[("eval_raw","Eval","#006b67")],path.parent/"eval_ranking",subtitle)
        return
    for mode,frame in data[data.setting!="price_levels"].groupby("mode"):
        cols=base+[("eval_snapshot","Snapshot","#ba5518"),("eval_cluster","Cluster","#006b67")]
        chart(frame,cols,path.parent/("ranking_"+mode),subtitle+"  /  "+mode)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--subtitle",default="October 2023   /   32 configurations   /   Held-out trading dates")
    args=parser.parse_args()
    render(args.file,args.subtitle)
