"""Paper statistics on a single completed set of formal runs."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from scripts.run_experiments import build_run_specs
from botsim.params import EXPERIMENT_NAMES
from scripts.paper_figures import MAJORITY, ALL_BAD, design_matrix

ALPHAS = ["alpha1", "alpha2", "alpha3"]
OUTCOMES = (MAJORITY, ALL_BAD)


def load_formal(folder, through=5):
    tables = []
    for i, name in enumerate(EXPERIMENT_NAMES[:through], 1):
        df = pd.read_csv(folder / f"{name}.csv")
        specs = pd.DataFrame(build_run_specs(name))
        keys = [*ALPHAS, "seed"]
        joined = specs.merge(df, on=keys, validate="one_to_one", suffixes=("_cfg", ""), how="outer", indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError(f"Missing formal keys in {name}")
        for col in ("n_h","max_ticks","threshold","placement","p_g","p_c","p_p","network_p","topology",
                    "propagate_mode","flip_rule","flip_resets_counts","flip_oneway"):
            if not joined[col].eq(joined[col+"_cfg"]).all():
                raise ValueError(f"Formal configuration mismatch: {name} {col}")
        if not df.ws_k.eq(4).all() or not (df.all_bad_tick.eq(df.Step) | (df.all_bad_tick.isna() & df.Step.eq(100))).all():
            raise ValueError(f"Incomplete observation window: {name}")
        bad=(df.n_h*df.alpha1).round()
        tables.append(df.assign(experiment=i,b=bad/df.n_h,g=(bad*df.alpha3).round()/df.n_h,
                                ic=(bad*df.alpha2).round()/df.n_h))
    return pd.concat(tables,ignore_index=True)


def regression(x,y):
    coef,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    rss=float(np.sum((y-x@coef)**2))
    return coef,rss,rank


def partial_test(full, reduced, denominator, y):
    _,rf,kf=regression(full,y)
    _,rr,kr=regression(reduced,y)
    _,rss,k=regression(denominator,y)
    df1,df2=kf-kr,len(y)-k
    if df1<=0 or df2<=0 or rss<=0:
        return (df1,df2,np.nan,np.nan,np.nan)
    ss=max(0,rr-rf)
    f=(ss/df1)/(rss/df2)
    return df1,df2,ss,f,stats.f.sf(f,df1,df2)


def surface_extrema(beta, bad, defender):
    """Evaluate the four corners and stationary points inside/on the design rectangle."""
    blo,bhi=min(bad),max(bad)
    dlo,dhi=min(defender),max(defender)
    _,b,d,bd,bb,dd=beta
    candidates=[(i,j) for i in (blo,bhi) for j in (dlo,dhi)]
    if dd:
        candidates.extend((i,-(d+bd*i)/(2*dd)) for i in (blo,bhi))
    if bb:
        candidates.extend((-(b+bd*j)/(2*bb),j) for j in (dlo,dhi))
    hess=np.array([[2*bb,bd],[bd,2*dd]])
    if np.linalg.matrix_rank(hess)==2:
        candidates.append(tuple(np.linalg.solve(hess,[-b,-d])))
    points=np.array([(i,j) for i,j in candidates if blo<=i<=bhi and dlo<=j<=dhi])
    values=design_matrix(points[:,0],points[:,1])@beta
    return [(float(values[k]),*points[k]) for k in (values.argmin(),values.argmax())]


def compute(df,out):
    out.mkdir(exist_ok=True,parents=True)
    aggregate=df.groupby(["experiment",*ALPHAS])
    for metric in OUTCOMES:
        aggregate[metric].agg(["count","size","mean","std"]).to_csv(out/f"conditions_{metric}.csv")
    anova=[]; power=[]; coefs=[]; fits=[]; surfaces=[]; extrema=[]
    for metric in OUTCOMES:
        single=df[df.experiment<=3].copy()
        single["ratio"]=np.select([single.experiment.eq(1),single.experiment.eq(2)],[single.b,single.ic],default=single.g)
        a=single.groupby(["experiment","ratio"],as_index=False)[metric].mean().dropna()
        e=a.experiment.to_numpy(); r=a.ratio.to_numpy(); y=a[metric].to_numpy()
        one=np.ones(len(a))
        types=np.column_stack([one,e==2,e==3])
        additive=np.column_stack([types,r])
        full=np.column_stack([additive,(e==2)*r,(e==3)*r])
        for name,A,B in (("type",additive,np.column_stack([one,r])),("ratio",additive,types),("type:ratio",full,additive)):
            anova.append([metric,name,len(y),*partial_test(A,B,full,y)])
        for exp, group in single.groupby("experiment"):
            valid=group.dropna(subset=[metric])
            if valid.empty: continue
            means=valid.groupby("ratio")[metric].agg(["mean","size"])
            grand=valid[metric].mean()
            ssb=((means["mean"]-grand)**2*means["size"]).sum()
            sst=((valid[metric]-grand)**2).sum()
            eta=ssb/sst if sst else np.nan
            effect=np.sqrt(eta/(1-eta)) if 0<=eta<1 else np.nan
            groups=len(means)
            def residual(n):
                df2=groups*(n-1)
                critical=stats.f.isf(.05,groups-1,df2)
                return stats.ncf.sf(critical,groups-1,df2,groups*n*effect**2)-.8
            n=np.nan
            if groups>1 and np.isfinite(effect) and effect>0:
                # Very small residual df can overflow the central F quantile.
                # Bracket in the numerically stable region before root finding.
                lower=1+0.1/groups
                if residual(lower)<=0<=residual(100000):
                    n=brentq(residual,lower,100000)
            power.append([metric,exp,len(valid),len(group),groups,eta,effect,n])
        # Shared parameter/seed cells from independent experiment grids describe the same run.
        unique=df.drop_duplicates([*ALPHAS,"seed"])
        c=unique.groupby(["b","g","ic"],as_index=False)[metric].mean().dropna()
        b,g,ic=(c[k].to_numpy() for k in ("b","g","ic"))
        y=c[metric].to_numpy();ones=np.ones(len(c))
        proposed=np.column_stack([ones,g>0,ic>0,b,g,ic,b*(g>0),b*(ic>0),b*g,b*ic])
        terms=["intercept","good_present","ic_present","bad","good","ic","bad:good_present","bad:ic_present","bad:good","bad:ic"]
        # Without Experiment 5, good bots occur at only one bad-bot dose.
        # Keep earlier terms in table order and flag non-identifiable interactions.
        keep=[]
        for j,term in enumerate(terms):
            if len(y) and np.linalg.matrix_rank(proposed[:,[*keep,j]])>len(keep):
                keep.append(j)
            else:
                coefs.append([metric,term,np.nan,np.nan,np.nan])
        X=proposed[:,keep]
        beta,rss,rank=regression(X,y)
        ss_total=np.sum((y-y.mean())**2); dof=len(y)-rank
        if rank!=X.shape[1] or dof<=0:
            fits.append([metric,len(y),rank,dof,np.nan,np.nan,np.nan,np.nan])
        else:
            se=np.sqrt(np.maximum(0,np.diag(np.linalg.pinv(X.T@X))*rss/dof))
            pvals=2*stats.t.sf(np.abs(beta/se),dof)
            coefs.extend([metric,terms[j],bb,s,p] for j,bb,s,p in zip(keep,beta,se,pvals))
            r2=1-rss/ss_total
            f=(ss_total-rss)/(rank-1)/(rss/dof)
            fits.append([metric,len(y),rank,dof,r2,1-(1-r2)*(len(y)-1)/dof,f,stats.f.sf(f,rank-1,dof)])
    for exp, defender in [(4,"alpha2"),(5,"alpha3")]:
        if exp not in df.experiment.values:
            continue
        for scope in ("full","paper_display"):
            data=df[df.experiment==exp]
            if scope=="paper_display": data=data[data.alpha1<=1]
            m=data.groupby(["alpha1",defender],as_index=False)[MAJORITY].mean().dropna()
            b,d=m.alpha1.to_numpy(),m[defender].to_numpy()
            X=design_matrix(b,d)
            beta,rss,rank=regression(X,m[MAJORITY].to_numpy())
            if rank==6:
                surfaces.append([exp,scope,len(m),*beta,2*beta[-1],rss])
                low,high=surface_extrema(beta,b,d)
                extrema.append([exp,scope,*low,*high])
    for name,values,columns in [
        ("anova",anova,"outcome term n df1 df2 ss F p"),
        ("power",power,"outcome experiment observed total groups eta_squared cohen_f reps_per_group_80pct"),
        ("ols_coefficients",coefs,"outcome term coefficient SE p"),
        ("ols_fit",fits,"outcome n rank residual_df R2 adjusted_R2 F p"),
        ("response_surfaces",surfaces,"experiment scope n intercept bad defender interaction bad_sq defender_sq defender_curvature RSS"),
        ("surface_extrema",extrema,"experiment scope min_time min_bad min_defender max_time max_bad max_defender")]:
        pd.DataFrame(values,columns=columns.split()).to_csv(out/f"{name}.csv",index=False)
    report = [
        "# BotSim 正式实验统计分析", "", "本报告包含实验 " + "、".join(map(str, sorted(df.experiment.unique()))) + "。", "",
        "每个实验条件运行 15 次。首次过半与全员转坏分别统计。达到 100 tick 仍未出现的事件记为未观测；"
        "时间均值及回归只使用相应事件已发生的运行，各条件的分母和达到次数保存在 conditions 文件中。",
        "", "## 表 4 功效分析", "",
        "对实验 1–3 分别以每次运行的终点时间为结果，按实际机器人比例分组，"
        "由组间平方和与总平方和求 η²，并换算 Cohen’s f。使用非中心 F 分布计算显著性水平 0.05、"
        "目标功效 0.80 的理论每组重复数。该估计使用本批次观测效果，不能独立验证原文功效。",
        "", "## 表 5 类型、比例与交互", "",
        "使用实验 1–3 每个条件的有效均值。比例按实际该类机器人数 / 人类数，类型作为分类变量。"
        "主效应使用加性模型的调整平方和，交互作用用完整模型与加性模型比较，共用完整模型的残差均方。"
        "原文未给出可直接确认统计单位和平方和类型的源数据。", "",
    ]
    for metric,term,n,df1,df2,ss,f,p in anova:
        report.append(f"- {metric}，{term}，条件数 {n}，F({df1},{df2})={f:.3g}，p={p:.3g}。")
    report.extend(["", "## 表 6 OLS", "",
                   "对本报告所含实验中共同出现的相同参数与种子去重，按实际三类机器人数 / 人类数的组合汇总。"
                   "全部条件都有坏机器人，坏机器人存在指标与截距完全共线，按原文结果表省去。"
                   "当只用实验 1–4 时，好机器人仅在 α₁＝0.2 时出现，涉及它的两项坏机器人交互无法"
                   "独立识别。系数表以空值标记线性相关项，拟合指标对应可识别的缩减模型。"
                   "采用普通 OLS 标准误。未达到终点的运行在条件均值中不贡献时间值；这些回归描述达到终点时的时间。", ""])
    for metric,n,rank,dfres,r2,adj,f,p in fits:
        report.append(f"- {metric}，有效条件 {n}，R²={r2:.4g}，调整 R²={adj:.4g}，模型 p={p:.3g}。")
    report.extend(["", "## 图 4 响应曲面", "",
                   "按实验 4、5 各条件首次过半的有效均值等权拟合二次曲面。"
                   "同时记录完整 α₁ 范围及 α₁ ≤ 1.0 的展示范围。", ""])
    for exp,scope,n,*coeff in surfaces:
        report.append(f"- 实验 {exp}，{scope}，条件数 {n}，有益机器人比例方向的二阶导数为 {coeff[-2]:.4g}。")
    peaks={row[0]:row[5] for row in extrema if row[1]=="paper_display"}
    if 4 in peaks and 5 in peaks and peaks[4]>0:
        report.extend(["",f"在两个比例均为 0.1–1.0 的共同展示区间，拟合曲面最大过半时间为："
                       f"好机器人 {peaks[5]:.2f} tick，纠错机器人 {peaks[4]:.2f} tick。"
                       f"以纠错机器人峰值为分母，相对差异为 {100*(peaks[5]/peaks[4]-1):.2f}%。"
                       "此处比较模型拟合的峰值，未单独测量部署成本。"])
    (out/"统计分析.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--through",type=int,choices=(4,5),default=5)
    args=parser.parse_args()
    scope=args.run_dir if args.through==5 else args.run_dir/"experiments_1_to_4"
    compute(load_formal(args.run_dir,through=args.through),scope/"statistics")
