"""
make_dataset.py - builds a SYNTHETIC "Ames-like" train.csv (1,460 rows x 81 columns).
Same column names, dtypes, missing-value patterns, skew and 2 GrLivArea outliers as the real Kaggle file,
so the whole pipeline runs end-to-end. For the official exam, swap in the real Kaggle train.csv.
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 1460
def P(a, size=None, p=None):
    if p is not None:
        p = np.asarray(p, float); p = p/p.sum()
    return rng.choice(a, size, p=p)

nb_tier = {"NoRidge":.42,"NridgHt":.40,"StoneBr":.38,"Timber":.20,"Veenker":.18,"Somerst":.15,"ClearCr":.12,"Crawfor":.10,
 "CollgCr":.07,"Blmngtn":.06,"Gilbert":.03,"NWAmes":.02,"SawyerW":.0,"Mitchel":-.04,"NAmes":-.07,"NPkVill":-.09,"Sawyer":-.11,
 "Blueste":-.13,"SWISU":-.18,"Edwards":-.2,"OldTown":-.24,"BrkSide":-.26,"BrDale":-.38,"IDOTRR":-.4,"MeadowV":-.42}
nbs = list(nb_tier); w = np.array([77,10,25,51,88,86,44,225,58,17,28,225,59,40,17,100,38,19,45,100,9,8,16,30,2],float); w=(w/w.sum())[:25]
w = np.resize(w,25); w/=w.sum()
neigh = P(nbs, n, p=w)
tier = np.array([nb_tier[x] for x in neigh])

qual = np.clip(np.round(rng.normal(6.0,1.3,n) + tier*2.2), 1, 10).astype(int)
yb = np.clip((2010 - rng.gamma(2.2, 22, n) - (qual-6)*-2).astype(int), 1872, 2010)
yr = np.where(rng.random(n)<.5, yb, np.maximum(yb, rng.integers(1950, 2011, n)))
yrsold = P([2006,2007,2008,2009,2010], n, p=[.2,.22,.21,.22,.15]); mosold = rng.integers(1,13,n)
cond = np.clip(np.round(rng.normal(5.6,1.1,n)),1,9).astype(int)

fl1 = np.clip(np.exp(rng.normal(6.95,.3,n) + .05*(qual-6)), 334, 4692).round()
has2 = rng.random(n) < (.42 + .03*(qual-6)); fl2 = np.where(has2, np.clip(rng.normal(700,260,n),0,2065), 0).round()
lowq = np.where(rng.random(n)<.017, rng.integers(80,573,n), 0)
gr = (fl1+fl2+lowq)
bsmt_none = rng.random(n) < .025
tb = np.where(bsmt_none, 0, np.clip(fl1*rng.normal(1.0,.18,n),0,6110)).round()
bf1 = np.where(bsmt_none,0,np.clip(tb*rng.uniform(0,.9,n),0,5644)).round(); bf2=np.where((rng.random(n)<.12)&~bsmt_none, rng.integers(30,1000,n),0)
bu = np.where(bsmt_none,0,np.clip(tb-bf1-bf2,0,None)).round()
lot = np.exp(rng.normal(9.15,.4,n)); lot[rng.random(n)<.012] *= rng.uniform(3,15); lot = np.clip(lot,1300,215245).round()
lf = np.clip(rng.normal(70,22,n)+ (lot>20000)*30,21,313).round(); lf = np.where(rng.random(n)<.177, np.nan, lf)
gcars = np.clip(np.round(1.0+.45*(qual-5)/1.5+rng.normal(0,.6,n)+(fl1>1200)*.3),0,4).astype(int); gcars[rng.random(n)<.03]=0
garea = np.where(gcars==0,0,np.clip(gcars*rng.normal(275,60,n),160,1418)).round()
nogar = gcars==0
fp = P([0,1,2,3], n, p=[.47,.42,.10,.01]); 
fb = P([1,2,3],n,p=[.5,.45,.05]); bfull = np.where(bsmt_none,0,P([0,1,2],n,p=[.58,.4,.02])); bhalf=np.where(bsmt_none,0,P([0,1],n,p=[.94,.06]))
fullb = np.clip(np.round(1+(gr>1600)*.6+rng.normal(.2,.5,n)),0,3).astype(int); halfb=P([0,1,2],n,p=[.63,.37,.0]).astype(int)
bed = np.clip(np.round(2+gr/900+rng.normal(0,.5,n)),0,8).astype(int); kit = P([1,2],n,p=[.95,.05])
rms = np.clip(np.round(2.5+gr/380+rng.normal(0,.7,n)),2,14).astype(int)
pool = np.where(rng.random(n)<.005, rng.integers(200,740,n), 0)
wood = np.where(rng.random(n)<.48, rng.gamma(2,70,n),0).round(); op = np.where(rng.random(n)<.55, rng.gamma(1.8,40,n),0).round()
enc = np.where(rng.random(n)<.14, rng.gamma(2,70,n),0).round(); ssn=np.where(rng.random(n)<.017,rng.integers(23,508,n),0)
scr = np.where(rng.random(n)<.08, rng.gamma(2,60,n),0).round(); misc = np.where(rng.random(n)<.04, rng.choice([400,500,700,1200,2000,8300],n),0)
mas = np.where(rng.random(n)<.6, rng.gamma(1.5,110,n),0).round(); mas = np.where(rng.random(n)<.005, np.nan, mas)

def qmap(base, noise=.55):
    s = np.clip(np.round((base-6)*.45+3.2+rng.normal(0,noise,n)),1,5).astype(int)
    return np.array(["Po","Fa","TA","Gd","Ex"])[s-1].astype(object)
exq=qmap(qual,.5); exc=np.where(rng.random(n)<.88,"TA",qmap(cond)); kq=qmap(qual,.6); heatq=np.where(rng.random(n)<.5,"Ex",qmap(qual+1))
bq=qmap(qual,.6).astype(object); bq[bsmt_none]=None; bc=np.where(rng.random(n)<.9,"TA",qmap(cond)).astype(object); bc[bsmt_none]=None
fq=qmap(qual,.7).astype(object); fq[fp==0]=None
gq=np.where(rng.random(n)<.9,"TA",qmap(qual)).astype(object); gq[nogar]=None
gcnd=np.where(rng.random(n)<.92,"TA",qmap(cond)).astype(object); gcnd[nogar]=None

def cat(vals, probs=None, na=None):
    v = P(vals, n, p=probs).astype(object)
    if na is not None: v[na]=None
    return v
gty = cat(["Attchd","Detchd","BuiltIn","Basment","CarPort","2Types"],[.6,.27,.06,.013,.006,.004],nogar)
gfin = cat(["Unf","RFn","Fin"],[.44,.30,.26],nogar)
gyb = np.where(nogar, np.nan, np.clip(yb + rng.integers(0,6,n),1900,2010))
d = pd.DataFrame({
 "Id":np.arange(1,n+1), "MSSubClass":P([20,30,40,45,50,60,70,75,80,85,90,120,160,180,190],n,p=[.37,.05,.003,.008,.1,.2,.04,.01,.04,.01,.035,.06,.04,.007,.02]),
 "MSZoning":cat(["RL","RM","FV","RH","C (all)"],[.79,.15,.045,.01,.005]), "LotFrontage":lf, "LotArea":lot, "Street":cat(["Pave","Grvl"],[.996,.004]),
 "Alley":cat(["Grvl","Pave"],[.55,.45], rng.random(n)<.938), "LotShape":cat(["Reg","IR1","IR2","IR3"],[.63,.33,.03,.01]),
 "LandContour":cat(["Lvl","Bnk","HLS","Low"],[.9,.043,.034,.023]), "Utilities":cat(["AllPub","NoSeWa"],[.999,.001]),
 "LotConfig":cat(["Inside","Corner","CulDSac","FR2","FR3"],[.72,.18,.065,.032,.003]), "LandSlope":cat(["Gtl","Mod","Sev"],[.95,.045,.005]),
 "Neighborhood":neigh, "Condition1":cat(["Norm","Feedr","PosN","Artery","RRAe","RRNn","RRAn","PosA","RRNe"],[.86,.055,.013,.033,.008,.003,.018,.005,.001]),
 "Condition2":cat(["Norm","Feedr","Artery","PosN","RRNn"],[.99,.004,.002,.002,.002]), "BldgType":cat(["1Fam","TwnhsE","Duplex","Twnhs","2fmCon"],[.84,.078,.036,.029,.021]),
 "HouseStyle":np.where(fl2>0, cat(["2Story","1.5Fin","SLvl","2.5Unf"],[.7,.2,.07,.03]), cat(["1Story","SFoyer","1.5Unf"],[.88,.08,.04])),
 "OverallQual":qual, "OverallCond":cond, "YearBuilt":yb, "YearRemodAdd":yr, "RoofStyle":cat(["Gable","Hip","Flat","Gambrel","Mansard"],[.78,.2,.013,.005,.002]),
 "RoofMatl":cat(["CompShg","Tar&Grv","WdShngl","WdShake","Metal"],[.98,.008,.006,.004,.002]),
 "Exterior1st":cat(["VinylSd","HdBoard","MetalSd","Wd Sdng","Plywood","CemntBd","BrkFace","WdShing","Stucco","AsbShng","BrkComm"],[.35,.15,.15,.14,.07,.04,.035,.02,.015,.015,.005]),
 "Exterior2nd":cat(["VinylSd","MetalSd","HdBoard","Wd Sdng","Plywood","CmentBd","Wd Shng","BrkFace","Stucco","AsbShng","ImStucc","Brk Cmn"],[.34,.15,.14,.135,.09,.04,.04,.017,.017,.014,.007,.005]),
 "MasVnrType":cat(["BrickFace","Stone","BrkCmn"],[.29,.09,.01],mas!=mas).copy(),
 "MasVnrArea":mas, "ExterQual":exq, "ExterCond":exc, "Foundation":cat(["PConc","CBlock","BrkTil","Slab","Stone","Wood"],[.44,.43,.10,.017,.004,.002]),
 "BsmtQual":bq,"BsmtCond":bc,"BsmtExposure":cat(["No","Av","Gd","Mn"],[.67,.15,.10,.08],bsmt_none),
 "BsmtFinType1":cat(["Unf","GLQ","ALQ","BLQ","Rec","LwQ"],[.29,.29,.15,.10,.09,.08],bsmt_none),"BsmtFinSF1":bf1,
 "BsmtFinType2":cat(["Unf","Rec","LwQ","BLQ","ALQ","GLQ"],[.88,.04,.03,.02,.01,.02],bsmt_none),"BsmtFinSF2":bf2,"BsmtUnfSF":bu,"TotalBsmtSF":tb,
 "Heating":cat(["GasA","GasW","Grav","Wall","OthW"],[.978,.012,.005,.003,.002]),"HeatingQC":heatq,"CentralAir":cat(["Y","N"],[.935,.065]),
 "Electrical":cat(["SBrkr","FuseA","FuseF","FuseP","Mix"],[.915,.065,.018,.002,.0]),
 "1stFlrSF":fl1,"2ndFlrSF":fl2,"LowQualFinSF":lowq,"GrLivArea":gr,"BsmtFullBath":bfull,"BsmtHalfBath":bhalf,"FullBath":fullb,"HalfBath":halfb,
 "BedroomAbvGr":bed,"KitchenAbvGr":kit,"KitchenQual":kq,"TotRmsAbvGrd":rms,"Functional":cat(["Typ","Min2","Min1","Mod","Maj1","Maj2","Sev"],[.93,.024,.02,.01,.01,.004,.002]),
 "Fireplaces":fp,"FireplaceQu":fq,"GarageType":gty,"GarageYrBlt":gyb,"GarageFinish":gfin,"GarageCars":gcars,"GarageArea":garea,"GarageQual":gq,"GarageCond":gcnd,
 "PavedDrive":cat(["Y","N","P"],[.92,.06,.02]),"WoodDeckSF":wood,"OpenPorchSF":op,"EnclosedPorch":enc,"3SsnPorch":ssn,"ScreenPorch":scr,"PoolArea":pool,
 "PoolQC":np.where(pool>0, cat(["Gd","Ex","Fa"],[.4,.3,.3]), None),"Fence":cat(["MnPrv","GdPrv","GdWo","MnWw"],[.4,.38,.17,.05],rng.random(n)<.808),
 "MiscFeature":np.where(misc>0, cat(["Shed","Gar2","Othr","TenC"],[.9,.05,.03,.02]), None),"MiscVal":misc,
 "MoSold":mosold,"YrSold":yrsold,"SaleType":cat(["WD","New","COD","ConLD","ConLw","ConLI","CWD","Oth","Con"],[.87,.084,.03,.006,.003,.003,.003,.002,.002]),
 "SaleCondition":cat(["Normal","Partial","Abnorml","Family","Alloca","AdjLand"],[.82,.086,.069,.014,.008,.003]),
})
# --- price
tbn = np.nan_to_num(tb)
lp = (0.105*(qual-6) + 0.46*np.log(gr/1500) + 0.09*np.log((tbn+300)/1100) + 0.045*gcars + 0.0035*(yb-1970)
      + 0.0015*(2010-yr)*-1 + 0.04*(fp>0) + 0.35*tier + 0.03*(cond-5) + 0.05*(d["CentralAir"]=="Y").values
      + 0.02*np.log(lot/9500) + 0.04*(d["SaleCondition"]=="Partial").values - 0.08*(d["SaleCondition"]=="Abnorml").values + rng.normal(0,.115,n))
price = np.exp(lp); price = price * (163000/np.median(price))
d["SalePrice"] = np.clip(price,34900,755000).round(-2).astype(int)
# --- the 2 famous outliers (huge area, low price) + 2 huge expensive (legit)
idx = d.index[(d.OverallQual>=9)].tolist()[:4]
for i,(g,p) in zip(idx,[(4676,184750),(5642,160000),(4316,755000),(3627,625000)]):
    d.loc[i,["1stFlrSF","GrLivArea","TotalBsmtSF","2ndFlrSF","LowQualFinSF"]] = [g*.6, g, g*.65, g*.4, 0]; d.loc[i,"1stFlrSF"]=round(g*.6); d.loc[i,"2ndFlrSF"]=g-round(g*.6)
    d.loc[i,"TotalBsmtSF"]=round(g*.65); d.loc[i,"SalePrice"]=p
    if p<200000: d.loc[i,"SaleCondition"]="Partial"
d.to_csv("train.csv", index=False)
open("DATASET_IS_SYNTHETIC.txt","w").write("train.csv was generated by make_dataset.py (synthetic, Ames-like). Replace with the Kaggle train.csv for official results.\n")
print(d.shape, "| missing cols:", int((d.isna().sum()>0).sum()), "| skew:", round(d.SalePrice.skew(),2), "| median:", d.SalePrice.median())
print(d[(d.GrLivArea>4000)][["GrLivArea","SalePrice"]])
print(d.groupby("Neighborhood").SalePrice.median().sort_values(ascending=False).head(3))
print(d.select_dtypes("number").corr()["SalePrice"].sort_values(ascending=False).head(6))
