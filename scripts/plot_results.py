"""Reproduce the analytical figure from exact formulae and the SDP record."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT=Path(__file__).resolve().parents[1]


def main():
    result=ROOT/"results"
    b=json.loads((result/"mub_baseline.json").read_text())
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(9.2,3.7),width_ratios=(1.05,1))
    teal,orange,black="#006e70","#bd5921","#252f39"
    c=np.linspace(.25,.76,400)
    ax.plot(c,.25+3*c**2*(1-c)**3,color=teal,label="POVM-dependent residual")
    ax.plot(c,(1-c)**2*(9*c**2+2*c+1)/4,color="#737d86",label="Uniform residual")
    ax.plot(.4,.35368,"o",color=teal,markersize=5)
    ax.annotate(r"$v(2/5)=0.35368$",(.4,.35368),(.46,.368),
                arrowprops=dict(arrowstyle="-",color=teal),color=teal)
    ax.set(xlabel="Response cutoff  c",ylabel="Visibility of the LHS model",
           ylim=(.12,.39),xlim=(.245,.765),title="A   Universal response model")
    ax.set_title(ax.get_title(),loc="left",weight="bold")
    ax.title.set_text("")
    ax.legend(loc="lower left",frameon=False,fontsize=8)
    ax.grid(axis="y",color="#e0e4e6",linewidth=.7)
    low,high=.35368,5/12
    ax2.axvspan(low,high,color="#f4e8d7",alpha=.85)
    ax2.hlines(3,.28,low,color=teal,lw=3)
    ax2.hlines(2,.28,high,color=black,lw=3)
    ax2.hlines(1,.28,b["analytic"],color="#6b7481",lw=3)
    for x,y,color,txt in [(low,3,teal,"0.35368"),(high,2,black,"5/12"),
                          (b["analytic"],1,"#6b7481","0.48176")]:
        ax2.plot(x,y,"o",color=color,markersize=5)
        ax2.text(x,y+.19,txt,ha="center",fontsize=9,color=color)
    ax2.text((low+high)/2,.48,"open interval",ha="center",color=orange,fontsize=8)
    ax2.set(yticks=[1,2,3],yticklabels=["Four MUB","All PVMs","All POVMs"],
            xlabel="Isotropic visibility  v",ylim=(.25,3.6),xlim=(.28,.505))
    ax2.set_title("B   Reach of explicit LHS models",loc="left",weight="bold")
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y",length=0)
    fig.tight_layout(w_pad=2)
    for ext in ("pdf","png"):
        fig.savefig(result/("steering_bounds."+ext),dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

