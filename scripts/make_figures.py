import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; P=ROOT/"data/processed"; F=ROOT/"report/figures"; F.mkdir(parents=True,exist_ok=True)
IND,COR,TEA,AMB,GRY="#5B3FD0","#E4572E","#17A398","#F2A541","#8F8AA8"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8F8AA8","axes.titleweight":"bold","axes.titlesize":11})
res=pd.read_csv(P/"dashboard_model_results.csv"); hist=pd.read_csv(P/"genre_distance_hist.csv"); cl=pd.read_csv(P/"genre_clusters.csv"); top=pd.read_csv(P/"genre_top60_matrix.csv",index_col=0)
sv=lambda n:plt.savefig(F/n,dpi=200,bbox_inches="tight",facecolor="white"); 
# 1 distribution
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
for a,(s,c,t,xl) in zip(ax,[("raw (millions)",TEA,"Raw distance","distance (millions)"),("log1p",IND,"log1p(distance): long low tail","log1p(distance)")]):
    h=hist[hist.scale==s]; a.bar((h.bin_left+h.bin_right)/2,h["count"]/1e3,width=(h.bin_right-h.bin_left).iloc[0],color=c); a.set_title(t); a.set_xlabel(xl); a.set_ylabel("pairs (thousands)")
plt.tight_layout(); sv("fig1_distribution.png"); plt.close()
# 2 outliers
d=res[res.section=="4 outliers"]; sc=list(dict.fromkeys(d.scenario)); x=np.arange(len(sc)); w=.38
fig,ax=plt.subplots(figsize=(8,3.4))
for k,(m,c) in enumerate([("RandomForest",IND),("LinearRegression",COR)]):
    v=d[d.model==m].set_index("scenario").loc[sc,"rmse"]; b=ax.bar(x+(k-.5)*w,v,w,label=m,color=c); ax.bar_label(b,fmt="%.2f",fontsize=8,padding=2)
ax.set_xticks(x); ax.set_xticklabels([s.replace(": ",":\n").replace(" (","\n(") for s in sc],fontsize=8); ax.set_ylabel("validation RMSE (log1p)"); ax.set_title("Outlier / skew treatment: lower is better"); ax.legend(frameon=False)
plt.tight_layout(); sv("fig2_outliers.png"); plt.close()
# 3 missing
d=res[res.section=="5 missing values"].iloc[:3]; lab=["Before:\nstored half","Naive fill:\nempty half = 0","After:\nmirrored"]
fig,ax=plt.subplots(1,2,figsize=(8.5,3.2))
b=ax[0].bar(lab,d.rmse,color=[GRY,COR,IND]); ax[0].bar_label(b,fmt="%.3f",fontsize=8,padding=2); ax[0].set_title("Validation RMSE (lower is better)")
b=ax[1].bar(lab,d["recall@20"],color=[GRY,COR,IND]); ax[1].bar_label(b,fmt="%.3f",fontsize=8,padding=2); ax[1].set_title("recall@20 (higher is better)")
for a in ax: a.tick_params(axis="x",labelsize=8)
plt.tight_layout(); sv("fig3_missing.png"); plt.close()
# 4 overfitting
rf=res[res.section=="6 overfitting RF"].copy(); rf["depth"]=rf.scenario.str.split().str[1].astype(int); al=res[res.section=="6 overfitting ALS"]
fig,ax=plt.subplots(1,2,figsize=(9,3.3))
ax[0].plot(rf.depth,rf.train_rmse,"o-",color=IND,label="train"); ax[0].plot(rf.depth,rf.val_rmse,"o-",color=COR,label="validation"); ax[0].set_xlabel("max depth"); ax[0].set_ylabel("RMSE (log1p)"); ax[0].set_title("Random Forest: gap opens with depth"); ax[0].legend(frameon=False)
x=np.arange(len(al)); ax[1].bar(x-.2,al.train_rmse,.4,color=IND,label="train"); ax[1].bar(x+.2,al.val_rmse,.4,color=COR,label="validation")
ax[1].set_xticks(x); ax[1].set_xticklabels([s.replace(", ","\n") for s in al.scenario],fontsize=8); ax[1].set_title("ALS: rank and regularisation"); ax[1].legend(frameon=False)
plt.tight_layout(); sv("fig4_overfitting.png"); plt.close()
# 5 final
f=res[res.section=="8 final test"]; m=f[f.model!="recommender"]; r=f[f.model=="recommender"]
fig,ax=plt.subplots(1,2,figsize=(9,3.3))
nm=["Mean\nbaseline","Random\nForest","ALS"]; b=ax[0].bar(nm,m.test_rmse,color=[GRY,COR,IND]); ax[0].bar_label(b,fmt="%.3f",fontsize=8,padding=2); ax[0].set_title("TEST RMSE (lower is better)")
nm=["ALS","Random","Hubs"]; b=ax[1].bar(nm,r["recall@20"],color=[IND,GRY,AMB]); ax[1].bar_label(b,fmt="%.3f",fontsize=8,padding=2); ax[1].set_title("TEST recall@20 (higher is better)")
plt.tight_layout(); sv("fig5_final.png"); plt.close()
# 6 map
names={}
from collections import Counter
for c,g in cl.groupby("cluster"):
    w=Counter(x for n in g.genre for x in n.replace("-"," ").split() if x not in {"music","the","of","de","la","pop"}); names[c]=f"C{c}: "+" / ".join(k for k,_ in w.most_common(3))
cols=[IND,COR,TEA,AMB,"#2E86AB","#C44569","#6B7A8F"]
fig,ax=plt.subplots(figsize=(7.6,5.4))
for c,g in cl.groupby("cluster"): ax.scatter(g.pca1,g.pca2,s=7,color=cols[c%7],alpha=.7,label=f"{names[c]} ({len(g)})")
ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.set_title("Genre map: PCA of ALS factors, KMeans k = 7"); ax.legend(frameon=False,fontsize=8,markerscale=2.2,loc="upper center",bbox_to_anchor=(0.5,-0.14),ncol=2)
plt.tight_layout(); sv("fig6_map.png"); plt.close()
# 7 heatmap
fig,ax=plt.subplots(figsize=(6.6,5.6)); s=top.iloc[:30,:30]; im=ax.imshow(s.values,cmap="viridis"); ax.set_xticks(range(30)); ax.set_yticks(range(30)); ax.set_xticklabels(s.columns,rotation=90,fontsize=6); ax.set_yticklabels(s.index,fontsize=6)
ax.spines[:].set_visible(False); cb=plt.colorbar(im,fraction=.046,pad=.02); cb.set_label("log1p(distance)"); ax.set_title("30 most popular genres")
plt.tight_layout(); sv("fig7_heatmap.png"); plt.close()
print(sorted(p.name for p in F.glob("*.png")))
