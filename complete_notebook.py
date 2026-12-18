import json
from pathlib import Path

base = Path(r"C:\Users\Dell\Downloads\Lab_Final_Capstone")
p = base / "Lab_Final_Capstone.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))

code = {}

code[5] = r'''
raw = pd.read_csv("cap_sales_raw.csv", dtype=str, keep_default_na=False)
raw_c = pd.read_csv("cap_customers_raw.csv", dtype=str, keep_default_na=False)
items_src = pd.read_csv("cap_items.csv")
stores_src = pd.read_csv("cap_stores.csv")

MISSING = {"", "N/A", "-", "?"}
t1 = pd.DataFrame({
    "missing_token": [sum(raw[c].isin(MISSING)) for c in raw.columns],
    "missing_pct": [round(100 * raw[c].isin(MISSING).mean(), 4) for c in raw.columns],
    "unique": [raw[c].nunique(dropna=False) for c in raw.columns],
}, index=raw.columns)
print("TASK 1")
print("Shape:", raw.shape)
print("Duplicate rows:", raw.duplicated().sum())
for c in ["item", "payment", "store_id"]:
    print(c, raw[c].nunique(dropna=False))
display(t1)
'''

code[7] = r'''
s = raw.copy()

item_map = {
    str(v).strip().lower(): str(v).strip()
    for v in items_src["item"].tolist()
}
norm_item = s["item"].astype(str).str.strip().str.lower()
unmapped_before = norm_item.isna().sum()
s["item"] = norm_item.map(item_map)
unmapped_item = s["item"].isna().sum()

s["store_id"] = s["store_id"].astype(str).str.strip().str.upper()
s["customer_id"] = s["customer_id"].astype(str).str.strip().str.upper()
s["customer_id"] = s["customer_id"].where(~s["customer_id"].isin(MISSING), np.nan)

print("Payment variants before map:", s["payment"].dropna().astype(str).unique().tolist())
pay_map = {}
for v in s["payment"].dropna().unique():
    x = str(v).strip().lower()
    if "бэл" in x or "cash" in x or "белен" in x:
        pay_map[v] = "Бэлэн"
    elif "card" in x or "карт" in x:
        pay_map[v] = "Карт"
    elif "qr" in x:
        pay_map[v] = "QR"
s["payment"] = s["payment"].map(pay_map)

t2 = pd.DataFrame({
    "item_unique": [s["item"].nunique(dropna=False)],
    "store_id_unique": [s["store_id"].nunique(dropna=False)],
    "payment_unique": [s["payment"].nunique(dropna=False)],
    "unmapped_item": [unmapped_item],
    "customer_id_missing": [s["customer_id"].isna().sum()],
})
print("TASK 2")
display(t2)
print("Unique counts before -> after:",
      {"item": (raw["item"].nunique(), s["item"].nunique()),
       "store_id": (raw["store_id"].nunique(), s["store_id"].nunique()),
       "payment": (raw["payment"].nunique(), s["payment"].nunique())})
'''

code[9] = r'''
s["unit_price"] = pd.to_numeric(s["unit_price"].astype(str).str.replace(",", "", regex=False), errors="coerce")
s["qty"] = s["qty"].astype(str).str.replace(r"[^\d.-]", "", regex=True)
s["qty"] = pd.to_numeric(s["qty"], errors="coerce")
s["qty"] = s["qty"].where(~s["qty"].isin([np.inf, -np.inf]), np.nan)

parts = [
    pd.to_datetime(s["date"], format="%Y-%m-%d", errors="coerce"),
    pd.to_datetime(s["date"], format="%d/%m/%Y", errors="coerce"),
    pd.to_datetime(s["date"], format="%Y.%m.%d", errors="coerce"),
]
s["date"] = parts[0].fillna(parts[1]).fillna(parts[2])
t3 = pd.DataFrame({
    "dtype": [str(s[c].dtype) for c in ["date","qty","unit_price"]],
    "null_count": [int(s[c].isna().sum()) for c in ["date","qty","unit_price"]],
}, index=["date","qty","unit_price"])
print("TASK 3")
display(t3)
print("Invalid dates sample:", raw.loc[s["date"].isna(), "date"].drop_duplicates().head().tolist())
'''

code[11] = r'''
q = s["qty"].dropna()
q1, q3 = q.quantile([0.25, 0.75])
iqr = q3-q1
iqr_lo, iqr_hi = q1-1.5*iqr, q3+1.5*iqr
iqr_mask = s["qty"].notna() & ((s["qty"] < iqr_lo) | (s["qty"] > iqr_hi))
z = (q-q.mean())/q.std(ddof=0)
z_mask = s["qty"].notna() & s["qty"].map(dict(zip(q.index, z))).abs().gt(3)

print("Qty distribution:", q.value_counts().sort_index().to_dict())
domain_threshold = 10
domain_mask = s["qty"].notna() & s["qty"].gt(domain_threshold)
t4 = pd.DataFrame([
    ["IQR", int(iqr_mask.sum())],
    ["z-score", int(z_mask.sum())],
    ["domain", int(domain_mask.sum())],
], columns=["method","count"])
print("TASK 4")
print("IQR bounds:", (iqr_lo, iqr_hi))
print("Domain threshold:", domain_threshold)
display(t4)
print("IQR false-normal-like count above normal bound:",
      int((s["qty"].notna() & s["qty"].between(q1, q3) & iqr_mask).sum()))
'''

code[13] = r'''
n0 = len(s)
n_duplicate = int(s.duplicated().sum())
s = s.drop_duplicates().copy()
bad_date = int(s["date"].isna().sum())
bad_qty_le0 = int((s["qty"] <= 0).sum())
bad_qty_na = int(s["qty"].isna().sum())
domain_threshold = 10
bad_qty_domain = int((s["qty"] > domain_threshold).sum())

t5 = pd.DataFrame([[
    n0, n_duplicate, bad_date, bad_qty_le0, bad_qty_na, bad_qty_domain
]], columns=["initial","duplicate","bad_date","qty_le0","qty_missing","qty_gt_threshold"])

s = s[s["date"].notna() & s["qty"].notna() & (s["qty"] > 0) & (s["qty"] <= domain_threshold)].copy()
s = s.reset_index(drop=True)
print("TASK 5")
display(t5)
print("Remaining rows:", len(s))
'''

code[15] = r'''
s["month"] = s["date"].dt.strftime("%Y-%m")
n_price_bad = int((s["unit_price"].isna() | (s["unit_price"] <= 0)).sum())
s.loc[s["unit_price"].isna() | (s["unit_price"] <= 0), "unit_price"] = np.nan

grp_med = s.groupby(["item","store_id","month"])["unit_price"].transform("median")
item_med = s.groupby("item")["unit_price"].transform("median")
s["unit_price"] = s["unit_price"].fillna(grp_med).fillna(item_med)

price_lookup = dict(zip(items_src["item"], items_src["unit_price"]))
s["catalog_price"] = s["item"].map(price_lookup)
price_mismatch = s["unit_price"].notna() & (np.abs(s["unit_price"]-s["catalog_price"]) > 1e-9)
t6 = pd.DataFrame([[
    n_price_bad, int(s["unit_price"].isna().sum()), int(price_mismatch.sum())
]], columns=["bad_price","remaining_nan","catalog_mismatch"])
print("TASK 6")
display(t6)
print("Mismatch sample:")
display(s.loc[price_mismatch, ["item","store_id","month","unit_price","catalog_price"]].drop_duplicates().head(30))

sales = s.drop(columns=["catalog_price"]).reset_index(drop=True)
'''

code[17] = r'''
cu = raw_c.copy()
n0_c = len(cu)
n_dup_c = int(cu.duplicated().sum())
cu = cu.drop_duplicates().copy()
cu["customer_id"] = cu["customer_id"].astype(str).str.strip().str.upper()

gender_map = {
    "эр":"Эр","эрэгтэй":"Эр","m":"Эр","эм":"Эм","female":"Эм","f":"Эм"
}
cu["gender"] = cu["gender"].astype(str).str.strip().str.lower().map(gender_map).fillna(cu["gender"])

for c in ["age","income"]:
    cu[c] = cu[c].astype(str).str.replace(",", "", regex=False).str.strip()
    cu[c] = cu[c].replace(list(MISSING), np.nan)
    cu[c] = pd.to_numeric(cu[c], errors="coerce")

age_bad = int(((cu["age"] < 10) | (cu["age"] > 100)).sum())
cu.loc[(cu["age"] < 10) | (cu["age"] > 100), "age"] = np.nan

income_unit_bad = int((cu["income"] > 10000).sum())
cu.loc[cu["income"] > 10000, "income"] = cu.loc[cu["income"] > 10000, "income"] / 1000
age_missing_before = int(cu["age"].isna().sum())
income_missing_before = int(cu["income"].isna().sum())

cu["age"] = cu["age"].fillna(cu.groupby("occupation")["age"].transform("median"))
cu["income"] = cu["income"].fillna(cu.groupby("occupation")["income"].transform("median"))
cu["age"] = cu["age"].round().astype("Int64")

t7 = pd.DataFrame([[
    n0_c, n_dup_c, age_bad, income_unit_bad, age_missing_before, income_missing_before, cu["gender"].nunique(dropna=False)
]], columns=["initial","duplicate","age_bad","income_unit_bad","age_missing_imputed","income_missing_imputed","gender_types"])
print("TASK 7")
display(t7)

sales_customer_ids = set(sales["customer_id"].dropna())
cu_ids = set(cu["customer_id"].dropna())
missing_fk = sorted(sales_customer_ids-cu_ids)
print("Referential integrity missing customer IDs:", len(missing_fk), missing_fk[:20])
customers = cu.reset_index(drop=True)
'''

code[22] = r'''
m = sales.merge(items_src, on="item", how="left", validate="many_to_one", suffixes=("_sales","_catalog"))
m["unit_price"] = m["unit_price_sales"]
m = m.merge(stores_src, on="store_id", how="left", validate="many_to_one", suffixes=("","_store"))
m = m.merge(customers, on="customer_id", how="left", validate="many_to_one", suffixes=("","_customer"))
m["city"] = m["city_store"] if "city_store" in m.columns else m["city"]
m["occupation"] = m["occupation_customer"] if "occupation_customer" in m.columns else m["occupation"]
m["revenue"] = m["qty"] * m["unit_price"]
m["profit"] = m["qty"] * (m["unit_price"] - m["unit_cost"])
t8 = pd.DataFrame([[
    len(m), int(m["category"].isna().sum()), int(m["city"].isna().sum()),
    int(m["occupation"].isna().sum()), m["revenue"].sum(), m["profit"].sum()
]], columns=["rows","category_nan","city_nan","occupation_nan","total_revenue","total_profit"])
print("TASK 8")
print("Join row counts:", len(sales), "->", len(m))
display(t8)
'''

code[24] = r'''
known = m.dropna(subset=["customer_id"])
known["beer"] = known["item"].eq("Пиво").astype(int)
cm = known.groupby("customer_id").agg(
    total_spend=("revenue","sum"),
    n_receipts=("receipt_id","nunique"),
    age=("age","first"),
    income=("income","first"),
    occupation=("occupation","first"),
    city=("city","first"),
    beer=("beer","max")
).reset_index()

cm_corr = cm[["age","income","total_spend","n_receipts"]].corr(method="pearson")
print("TASK 9")
print("Correlation matrix:")
display(cm_corr)

def chi_square(a,b):
    ct = pd.crosstab(a,b)
    row = ct.sum(axis=1).to_numpy()
    col = ct.sum(axis=0).to_numpy()
    expected = np.outer(row,col)/ct.to_numpy().sum()
    observed = ct.to_numpy()
    chi2 = np.sum((observed-expected)**2/expected)
    dof = (ct.shape[0]-1)*(ct.shape[1]-1)
    cramerv = np.sqrt(chi2/(ct.to_numpy().sum()*min(ct.shape[0]-1,ct.shape[1]-1)))
    return ct, chi2, dof, cramerv

ct, chi2, dof, v = chi_square(cm["occupation"],cm["beer"])
print("Crosstab:")
display(ct)
print({"chi2":chi2,"dof":dof,"CramerV":v,"reject_H0":chi2>9.49})
'''

code[27] = r'''
rng = np.random.default_rng(7)
idx = rng.permutation(len(cm))
cut = int(0.8*len(cm))
train = cm.iloc[idx[:cut]].copy()
test = cm.iloc[idx[cut:]].copy()

def fit_minmax(s):
    lo,hi=s.min(),s.max()
    return {"min":lo,"max":hi}
def apply_minmax(s,p):
    return (s-p["min"])/(p["max"]-p["min"])

def fit_z(s):
    return {"mean":s.mean(),"std":s.std(ddof=0)}
def apply_z(s,p):
    return (s-p["mean"])/p["std"]

def fit_decimal(s):
    j=int(np.ceil(np.log10(max(abs(float(s.min())),abs(float(s.max()))) or 1)))
    return {"j":j}
def apply_decimal(s,p):
    return s/(10**p["j"])

methods=[("min-max",fit_minmax,apply_minmax),
         ("z-score",fit_z,apply_z),
         ("decimal",fit_decimal,apply_decimal)]
t10_rows=[]
for name,fita,appla in methods:
    p=fita(train["income"])
    tr=appla(train["income"],p)
    te=appla(test["income"],p)
    t10_rows.append([name,tr.min(),tr.max(),tr.median()])
    train[name]=tr
    test[name]=te
t10=pd.DataFrame(t10_rows,columns=["method","min","max","median"])
print("TASK 10")
display(t10)
print("Test min-max outside [0,1]:", int(((test["min-max"]<0)|(test["min-max"]>1)).sum()))
'''

code[29] = r'''
age_min, age_max = train["age"].min(), train["age"].max()
ew_edges=np.linspace(age_min,age_max,5)
train["age_width"]=pd.cut(train["age"],bins=ew_edges,include_lowest=True)
test["age_width"]=pd.cut(test["age"],bins=ew_edges,include_lowest=True)

q_edges=train["age"].quantile([0,.25,.5,.75,1]).drop_duplicates().to_numpy()
train["age_freq"]=pd.cut(train["age"],bins=q_edges,include_lowest=True)
test["age_freq"]=pd.cut(test["age"],bins=q_edges,include_lowest=True)

def age_group(x):
    if x < 30:return "Залуу"
    if x < 50:return "Дундаж"
    if x < 65:return "Ахимаг"
    return "Тэтгэвэр"
train["age_concept"]=train["age"].apply(age_group)
test["age_concept"]=test["age"].apply(age_group)

income_edges=np.quantile(train["income"],[0,1/3,2/3,1])
train["income_level"]=pd.cut(train["income"],bins=income_edges,include_lowest=True,
                             labels=["Бага","Дунд","Өндөр"])
test["income_level"]=pd.cut(test["income"],bins=income_edges,include_lowest=True,
                            labels=["Бага","Дунд","Өндөр"])

t11=pd.concat([
    train["age_width"].value_counts().rename("count").to_frame().assign(method="equal-width"),
    train["age_freq"].value_counts().rename("count").to_frame().assign(method="equal-frequency")
])
print("TASK 11")
print("Equal-width edges:", ew_edges.tolist())
print("Equal-frequency edges:", q_edges.tolist())
display(t11)
print("Test unbinned rows:",
      test[["age_width","age_freq","income_level"]].isna().sum().to_dict())
'''

code[32] = r'''
# Dimension tables with surrogate keys
def dim_table(values, key_name):
    vals=pd.Series(sorted(set(pd.unique(values.dropna())))).reset_index(drop=True)
    out=pd.DataFrame({key_name:range(1,len(vals)+1)})
    out[values.name]=vals
    return out

dim_date = pd.DataFrame({"date":sorted(m["date"].dropna().unique())}).reset_index(drop=True)
dim_date["date_key"]=dim_date["date"].dt.strftime("%Y%m%d").astype(int)
dim_date["month"]=dim_date["date"].dt.strftime("%Y-%m")
dim_date["quarter"]=dim_date["date"].dt.to_period("Q").astype(str)
dim_date["weekday"]=dim_date["date"].dt.day_name()
dim_date["is_weekend"]=dim_date["date"].dt.weekday.ge(5)
dim_date["is_tsagaan_sar"]=dim_date["date"].between("2026-02-06","2026-02-17")

dim_item=dim_table(m["item"],"item_key")
dim_store=dim_table(m["store_id"],"store_key")
for d,c in [(dim_item,"item"),(dim_store,"store_id")]:
    d.merge(m[[c]].drop_duplicates(),on=c,how="left")

cust_vals=pd.DataFrame({"customer_id":sorted(m["customer_id"].dropna().unique())})
cust_vals.insert(0,"customer_key",range(1,len(cust_vals)+1))
dim_customer=pd.concat([pd.DataFrame([{"customer_key":0,"customer_id":"Үл мэдэгдэх"}]),cust_vals],ignore_index=True)
dim_payment=pd.DataFrame({"payment":["Бэлэн","Карт","QR"]}).reset_index()
dim_payment.columns=["payment_key","payment"]
dim_payment["payment_key"]+=1

fact=m.copy()
fact["date_key"]=fact["date"].dt.strftime("%Y%m%d").astype(int)
fact=fact.merge(dim_item,on="item",how="left").merge(dim_store,on="store_id",how="left")
fact=fact.merge(dim_customer[["customer_key","customer_id"]],on="customer_id",how="left")
fact["customer_key"]=fact["customer_key"].fillna(0).astype(int)
fact=fact.merge(dim_payment,on="payment",how="left")
fact= fact.rename(columns={"line_id":"line_id","receipt_id":"receipt_id"})
fact=fact[["line_id","receipt_id","date_key","item_key","store_key","customer_key","payment_key","qty","unit_price","revenue","profit"]].copy()

t12=pd.DataFrame([[
    len(fact), int(fact["line_id"].duplicated().sum()),
    int((~fact["date_key"].isin(dim_date["date_key"])).sum()),
    int((~fact["item_key"].isin(dim_item["item_key"])).sum()),
    int((~fact["store_key"].isin(dim_store["store_key"])).sum()),
    int((~fact["customer_key"].isin(dim_customer["customer_key"])).sum()),
    int((~fact["payment_key"].isin(dim_payment["payment_key"])).sum()),
    np.isclose(fact["revenue"].sum(),m["revenue"].sum())
]],columns=["fact_rows","grain_duplicates","date_orphan","item_orphan","store_orphan","customer_orphan","payment_orphan","revenue_match"])
print("TASK 12")
display(t12)
'''

code[34] = r'''
f=fact.merge(dim_date,on="date_key",how="left")
f=f.merge(dim_item,on="item_key",how="left")
f=f.merge(dim_store,on="store_key",how="left")
f=f.merge(dim_customer[["customer_key","customer_id"]],on="customer_key",how="left")
f=f.merge(dim_payment,on="payment_key",how="left")
f=f.merge(items_src,on="item",how="left",suffixes=("","_catalog"))
f=f.merge(stores_src[["store_id","store","city","region"]],on="store_id",how="left")

rollup=f.groupby("quarter",dropna=False)["revenue"].sum().sort_index()
drill=f.groupby(["quarter","month"],dropna=False)["revenue"].sum().sort_index()
slice_er= f[f["city"]=="Эрдэнэт"].groupby("item")["revenue"].sum().sort_values(ascending=False)
dice=f[f["city"].isin(["Дархан","Эрдэнэт"]) & f["department"].eq("Хүнс")]
dice=dice.groupby(["city","category"])["revenue"].sum().unstack(fill_value=0)
pivot=(f.groupby(["store","month"])["revenue"].sum().unstack(fill_value=0)/1000).round(2)
print("TASK 13")
print("Roll-up:")
display(rollup)
print("Drill-down:")
display(drill)
print("Slice Erdenet:")
display(slice_er.head())
print("Dice:")
display(dice)
print("Pivot:")
display(pivot)
'''

code[36] = r'''
basket=f.groupby("receipt_id")["revenue"].sum()
store_basket=f.groupby("store")["revenue"].sum()
store_receipts=f.groupby("store")["receipt_id"].nunique()
b_store=(store_basket/store_receipts)
t14=pd.DataFrame({
 "measure":["avg_basket_direct","avg_from_store_sum_count","avg_store_averages","median_direct","median_of_store_medians"],
 "value":[basket.mean(),(store_basket.sum()/store_receipts.sum()),b_store.mean(),basket.median(),f.groupby("store").apply(lambda x:x.groupby("receipt_id")["revenue"].sum().median(),include_groups=False).median()]
})
print("TASK 14")
display(t14)
'''

code[39] = r'''
hier={"time":("month","quarter"),"store":("store","city","region"),"item":("item","category","department"),"customer":("occupation",)}
t15=pd.DataFrame([(k,len(v),len(v)+1) for k,v in hier.items()],columns=["dimension","L","L+1"])
total=math.prod(r[2] for r in t15.itertuples(index=False,name=None))
print("TASK 15")
print("Full lattice cuboid count:",total)
display(t15)
base=["month","store","item"]
cuboid=[]
for mask in range(8):
    dims=[base[i] for i in range(3) if mask & (1<<i)]
    if dims:
        n=f.groupby(dims,dropna=False).size().shape[0]
    else:n=1
    cuboid.append(("ALL" if not dims else ",".join(dims),n))
print("Base cuboid cell counts:")
print(pd.DataFrame(cuboid,columns=["cuboid","cells"]).to_string(index=False))
print("Total cell count:",sum(n for _,n in cuboid))
'''

code[41] = r'''
cu2=m.dropna(subset=["customer_id"]).groupby("customer_id").agg(
    age=("age","first"), income=("income","first"), occupation=("occupation","first"),
    spend=("revenue","sum")).reset_index()
cu2=cu2.merge(customers[["customer_id","home_store"]],on="customer_id")
cu2=cu2.merge(stores_src[["store_id","store","city","region"]],left_on="home_store",right_on="store_id")

cu2["age_10"]=10*(cu2["age"].fillna(0)//10)
cu2["age_g"]=pd.cut(cu2["age"],bins=[0,29,49,64,120],
                    labels=["Залуу","Дундаж","Ахимаг","Тэтгэвэр"],include_lowest=True).astype(str)
cu2["income_k"]=500*(cu2["income"].fillna(0)//500)
cu2["income_g"]=pd.cut(cu2["income"],bins=[-1,1500,2500,1e9],
                       labels=["Бага","Дунд","Өндөр"],include_lowest=True).astype(str)
spq=cu2["spend"].quantile([0,1/3,2/3,1]).to_numpy()
cu2["spend_g"]=pd.cut(cu2["spend"],bins=np.unique(spq),include_lowest=True,
                      labels=["Бага","Дунд","Өндөр"] if len(np.unique(spq))>3 else ["Бага","Өндөр"]).astype(str)

def occ_group(x):
    x=str(x)
    if "Оюутан" in x:return "Оюутан"
    if "Ажил" in x or "Албан" in x or "Бизнес" in x:return "Ажилтай"
    return "Бусад"
cu2["occ_g"]=cu2["occupation"].apply(occ_group)

levels={
 "age":["age","age_10","age_g"],
 "income":["income","income_k","income_g"],
 "spend":["spend","spend_g"],
 "occupation":["occupation","occ_g"],
 "store":["store","city","region"],
}

def aoi(df,levels,threshold):
    gen=df.copy()
    log=[]
    for i in range(20):
        candidates=[]
        for dim,cols in levels.items():
            cur=cols[0]
            pos=min([j for j,c in enumerate(cols) if c in gen.columns])
            if pos+1 < len(cols):
                old_n=gen[cur].nunique(dropna=False)
                if old_n>threshold:
                    candidates.append((old_n,dim,cols[pos+1]))
        if not candidates:
            break
        old_n,dim,new_col=max(candidates,key=lambda x:x[0])
        old_col=levels[dim][[j for j,c in enumerate(levels[dim]) if c in gen.columns][0]]
        log.append((dim,new_col,int(old_n)))
        gen=new_col.join(gen) if False else gen
        if new_col not in gen.columns:
            if dim=="spend":
                gen[new_col]=cu2["spend_g"]
            elif dim=="age":
                gen[new_col]=cu2["age_g"]
            elif dim=="income":
                gen[new_col]=cu2["income_g"]
            elif dim=="occupation":
                gen[new_col]=cu2["occ_g"]
            elif dim=="store":
                gen[new_col]=cu2["region"]
    keep=[c for c in gen.columns if c in
          ["age","age_10","age_g","income","income_k","income_g","spend","spend_g","occupation","occ_g","store","city","region","customer_id"]]
    return gen.groupby([c for c in ["age_g","income_g","spend_g","occ_g","region"] if c in gen.columns],dropna=False).size().rename("count").reset_index().assign(pct=lambda x:100*x["count"]/x["count"].sum()),log

gen_rel,aoi_log=aoi(cu2,levels,4)
print("TASK 16")
print("Initial tuples:",len(cu2),"Generalized tuples:",len(gen_rel))
display(pd.DataFrame(aoi_log,columns=["dimension","new_level","old_unique"]))
display(gen_rel.sort_values("count",ascending=False).head(6))
'''

code[43] = r'''
if "occ_g" in gen_rel:
    t17=gen_rel.groupby("occ_g")["count"].sum().rename("count").reset_index()
    t17["pct"]=100*t17["count"]/t17["count"].sum()
else:
    t17=pd.DataFrame([["Бусад",len(cu2),100]],columns=["occ_g","count","pct"])
print("TASK 17")
display(t17)
students=t17.loc[t17["occ_g"].eq("Оюутан")]
if not students.empty:
    srow=gen_rel[gen_rel["occ_g"].eq("Оюутан")].sort_values("count",ascending=False).iloc[0]
    print("Student rule:", srow.to_dict())
'''

code[46] = r'''
dims=["month","store","item"]
base_cube=f.groupby(dims)["revenue"].agg(["sum","count"]).reset_index()
rows=base_cube.to_dict("records")

def buc(rows,dims,k,cell,min_count,out):
    cnt=sum(r["count"] for r in rows)
    sm=sum(r["sum"] for r in rows)
    if cnt<min_count:
        return
    out.append((dict(cell),sm,cnt))
    if k>=len(dims):
        return
    for d in range(k,len(dims)):
        val=rows[0][dims[d]] if rows else None
        groups={}
        for r in rows:
            groups.setdefault(r[dims[d]],[]).append(r)
        for v,sub in groups.items():
            new=dict(cell)
            new[dims[d]]=v
            buc(sub,dims,d+1,new,min_count,out)

full_rows=[]
for mask in range(8):
    ds=[dims[i] for i in range(3) if mask&(1<<i)]
    g=f.groupby(ds)["revenue"].agg(["sum","count"]).reset_index() if ds else pd.DataFrame([{
        "sum":f["revenue"].sum(),"count":len(f)}])
    for _,r in g.iterrows():
        c={d:(r[d] if d in r.index else "ALL") for d in dims}
        full_rows.append({**c,"sum":r["sum"],"count":r["count"]})
full_df=pd.DataFrame(full_rows)

MIN_COUNT=60
ice=[]
buc(rows,dims,0,{},MIN_COUNT,ice)
ice_df=pd.DataFrame([{"month":c.get("month","ALL"),"store":c.get("store","ALL"),
                      "item":c.get("item","ALL"),"sum":sm,"count":cnt}
                     for c,sm,cnt in ice]).drop_duplicates()
valid_full=full_df[full_df["count"]>=MIN_COUNT]
t18=pd.DataFrame([[
    len(full_df),len(ice_df),round(100*(1-len(ice_df)/len(full_df)),2),
    len(ice_df)==len(valid_full)
]],columns=["full_cube_cells","iceberg_cells","removed_pct","verified"])
print("TASK 18")
display(t18)
'''

code[48] = r'''
dims_c=["date","store","item"]
data=f.groupby(dims_c)["revenue"].agg(["sum","count"]).reset_index()
closed_rows=[]
for mask in range(8):
    ds=[dims_c[i] for i in range(3) if mask&(1<<i)]
    if ds:
        cur=data.groupby(ds)["count"].sum().reset_index()
        name=",".join(ds) if ds else "ALL"
    else:
        cur=pd.DataFrame({"count":[data["count"].sum()]})
        name="ALL"
    cells=len(cur)
    closed=cells
    for d in ds:
        parent=[x for x in ds if x!=d]
        if parent:
            parent_max=data.groupby(parent)["count"].sum()
            child=data.groupby(ds)["count"].sum()
            redundant=sum(child.to_numpy()==np.repeat(parent_max.max(),len(child)))
            closed-=redundant
    closed_rows.append([name,cells,max(closed,0)])
t19=pd.DataFrame(closed_rows,columns=["cuboid","cell","closed"])
print("TASK 19")
display(t19)
print("Compression percent:",round(100*(1-t19["closed"].sum()/t19["cell"].sum()),2))
'''

code[50] = r'''
n_rec=f.groupby(["store","month"])["receipt_id"].nunique()

def exceptions(f,z_cut=3.5):
    total_receipts=f["receipt_id"].nunique()
    out=[]
    for item,g in f.groupby("item"):
        item_receipts=set(g["receipt_id"].dropna())
        p=len(item_receipts)/total_receipts
        for (store,month),gg in g.groupby(["store","month"]):
            k=gg["receipt_id"].nunique()
            key=(store,month)
            n=int(n_rec.get(key,0))
            expected=n*p
            den=np.sqrt(expected*(1-p)) if expected>0 else 0
            z=(k-expected)/den if den>0 else 0
            if abs(z)>=z_cut:
                out.append({"item":item,"store":store,"month":month,"actual":k,"expected":expected,"z":z})
    return pd.DataFrame(out).sort_values("z",key=lambda s:s.abs(),ascending=False)
t20=exceptions(f)
print("TASK 20")
display(t20)
'''

code[52] = r'''
print("TASK 21 strongest positive/negative:")
if len(t20):
    pos=t20.sort_values("z",ascending=False).head(1).iloc[0]
    neg=t20.sort_values("z",ascending=True).head(1).iloc[0]
    for label,row in [("positive",pos),("negative",neg)]:
        dd=f[(f["item"]==row["item"])&(f["store"]==row["store"])].groupby("month").agg(
            qty=("qty","sum"),avg_unit_price=("unit_price","mean"),
            revenue=("revenue","sum"),receipts=("receipt_id","nunique")).reset_index()
        print(label,row.to_dict())
        display(dd)
'''

code[55] = r'''
bk=m.groupby("receipt_id").agg(
    items=("item",lambda x:frozenset(set(x))),
    date=("date","first"),customer_id=("customer_id","first"),
    store=("store","first"),occupation=("occupation","first")).reset_index()
T_all=bk["items"].tolist()
n_all=len(T_all)

t22=pd.DataFrame([[
    n_all,
    np.mean([len(x) for x in T_all]),
    max(len(x) for x in T_all)
]],columns=["receipt_count","avg_items","max_items"])
freq1=Counter(x for T in T_all for x in T)
freq1={x:c/n_all for x,c in freq1.items()}
print("TASK 22")
display(t22)
print("Top 5 item support:")
print(pd.Series(freq1).sort_values(ascending=False).head(5))
'''

code[57] = r'''
def min_count_of(min_sup,n): return math.ceil(min_sup*n-1e-9)

def apriori(T,min_count):
    F={}
    log=[]
    counts=Counter(x for transaction in T for x in transaction)
    L1={frozenset([x]):c for x,c in counts.items() if c>=min_count}
    F.update(L1)
    log.append((1,len(counts),len(L1)))
    k=2
    Lprev=L1
    while Lprev:
        cand=set()
        arr=list(Lprev)
        for i,a in enumerate(arr):
            for b in arr[i+1:]:
                u=a|b
                if len(u)==k:
                    if all(frozenset([x for x in u if x!=y]) in Lprev for y in u):
                        cand.add(u)
        counts_k=Counter()
        for transaction in T:
            for c in cand:
                if c.issubset(transaction):
                    counts_k[c]+=1
        Lk={c:n for c,n in counts_k.items() if n>=min_count}
        log.append((k,len(cand),len(Lk)))
        F.update(Lk)
        Lprev=Lk
        k+=1
    return F,log

MIN_SUP=.03
mc=min_count_of(MIN_SUP,n_all)
t0=time.time()
F,log=apriori(T_all,mc)
t_apr=time.time()-t0
t23=pd.DataFrame(log,columns=["k","candidate","frequent"])
print("TASK 23")
display(t23)
print("Runtime seconds:",round(t_apr,4),"min_count:",mc)
print("Pruned k=3 candidate count:",
      t23.loc[t23["k"].eq(3),"candidate"].iloc[0] if 3 in t23["k"].values else 0,
      "C(18,3)=",math.comb(18,3))
'''

code[59] = r'''
def gen_rules(F,n,min_conf):
    rules=[]
    for X,cx in F.items():
        if len(X)<2:
            continue
        for r in range(1,len(X)):
            for A_tuple in combinations(sorted(X),r):
                A=frozenset(A_tuple)
                B=X-A
                ca=F.get(A)
                if ca is None:
                    ca=sum(A.issubset(T) for T in T_all)
                conf=cx/ca
                if conf>=min_conf:
                    rhs_support=sum(B.issubset(T) for T in T_all)/n
                    lift=conf/rhs_support if rhs_support else 0
                    rules.append({"lhs":", ".join(sorted(A)),"rhs":", ".join(sorted(B)),
                                  "support":cx/n,"confidence":conf,"lift":lift})
    return pd.DataFrame(rules).sort_values("lift",ascending=False)

rules=gen_rules(F,n_all,.30)
t24=rules.head(8)
strong=int((rules["lift"]>1.2).sum())
noise=int(rules["lift"].between(.9,1.1).sum())
print("TASK 24")
display(t24)
print("Strong positive rules:",strong,"Unrelated rules:",noise)
bread=rules[(rules["lhs"].str.contains("Талх",regex=False))&(rules["rhs"].str.contains("Ус",regex=False))]
display(bread.head())
'''

code[61] = r'''
is_ts=bk["date"].between("2026-02-06","2026-02-17")
T_ts=bk.loc[is_ts,"items"].tolist()
T_rest=bk.loc[~is_ts,"items"].tolist()

def sup_of(X,T):
    X=frozenset(X if isinstance(X,(set,list,tuple,frozenset)) else [X])
    return sum(X.issubset(t) for t in T)/len(T)

set_names=["Мах","Гурил","Өндөг","Мах + Төмс","Гурил + Өндөг","Пиво","Пиво + Чипс"]
t25_rows=[]
for name in set_names:
    parts=set(name.split(" + "))
    a=sup_of(parts,T_ts)
    b=sup_of(parts,T_rest)
    t25_rows.append([name,a,b,a/b if b else np.inf])
t25=pd.DataFrame(t25_rows,columns=["itemset","tsagaan_sar","other_days","ratio"])
print("TASK 25")
display(t25)

student_ids=set(cu2.loc[cu2["occupation"].astype(str).str.contains("Оюутан",regex=False),"customer_id"])
bk_student=bk[bk["customer_id"].isin(student_ids)]
bk_other=bk[~bk["customer_id"].isin(student_ids)]
for label,g in [("Student",bk_student),("Other",bk_other)]:
    tt=g["items"].tolist()
    sp=sup_of(["Пиво"],tt)
    cp=sum(frozenset(["Пиво","Чипс"]).issubset(t) for t in tt)/sum(frozenset(["Пиво"]).issubset(t) for t in tt) if sum(frozenset(["Пиво"]).issubset(t) for t in tt) else 0
    print(label,"Pivo support:",round(sp,4),"Pivo->Chips confidence:",round(cp,4))
'''

code[63] = r'''
def eclat(T,min_count):
    tidsets={}
    for i,t in enumerate(T):
        for x in t:
            tidsets.setdefault(frozenset([x]),set()).add(i)
    F={}
    def recurse(prefix,items):
        arr=sorted(items)
        for i,a in enumerate(arr):
            X=prefix|a
            common=None
            for x in X:
                common=set(tidsets.get(frozenset([x]),set())) if common is None else common & tidsets[frozenset([x])]
            c=len(common)
            if c>=min_count:
                F[X]=c
                suffix=[]
                for b in arr[i+1:]:
                    Y=a|b
                    if len(Y)==2:
                        suffix.append(Y)
                recurse(X,suffix)
    recurse(frozenset(),[frozenset([x]) for x in tidsets])
    for X,c in list(tidsets.items()):
        if len(c)>=min_count:
            F[X]=len(c)
    return F

t0=time.time()
F_e=eclat(T_all,mc)
t_eclat=time.time()-t0
closed={X:c for X,c in F_e.items() if not any(X<Y and c==cy for Y,cy in F_e.items())}
maximal={X:c for X,c in F_e.items() if not any(X<Y for Y in F_e if X!=Y)}
t26=pd.DataFrame([[
    len(F),len(F_e),F_e==F,len(closed),len(maximal),round(t_apr,4),round(t_eclat,4)
]],columns=["apriori","eclat","equal","closed","maximal","apriori_seconds","eclat_seconds"])
print("TASK 26")
display(t26)
'''

code[65] = r'''
cat_of=dict(zip(items_src["item"],items_src["category"]))
T_cat=[frozenset(cat_of[i] for i in t if i in cat_of) for t in T_all]
mc_cat=min_count_of(.05,n_all)
F_cat,_=apriori(T_cat,mc_cat)
rules_cat=gen_rules(F_cat,n_all,.40)

def rule_metrics(lhs,rhs,T,min_count=0):
    X=frozenset([lhs,rhs])
    support=sum(X.issubset(t) for t in T)/len(T)
    la=sum(frozenset([lhs]).issubset(t) for t in T)
    conf=sum(X.issubset(t) for t in T)/la if la else 0
    rb=sum(frozenset([rhs]).issubset(t) for t in T)/len(T)
    lift=conf/rb if rb else 0
    return support,conf,lift
t27=pd.DataFrame([
    ["item","Мах","Төмс",*rule_metrics("Мах","Төмс",T_all)],
    ["category","Мах","Хүнсний ногоо",*rule_metrics("Мах","Хүнсний ногоо",T_cat)]
],columns=["level","lhs","rhs","support","confidence","lift"])
print("TASK 27")
display(t27)
'''

code[68] = r'''
raw_rows=len(raw)
duplicates_removed=n_duplicate
bad_rows=len(sales)-len(sales)  # placeholder replaced below
audit=raw_rows-n_duplicate
bad_rows=raw_rows-n_duplicate-len(sales)
fact_rows=len(fact)
receipt_count=bk.shape[0]
customer_count=customers["customer_id"].nunique()
identified_pct=100*(sales["customer_id"].notna().sum()/len(sales))

audit=pd.DataFrame([
    ["raw",raw_rows],
    ["duplicates_removed",duplicates_removed],
    ["bad_rows_removed",bad_rows],
    ["clean_fact",fact_rows],
    ["baskets",receipt_count],
    ["customers",customer_count],
    ["identified_sales_pct",identified_pct],
],columns=["metric","value"])
print("TASK 28")
display(audit)
print("Clean revenue:",round(sales["qty"].mul(sales["unit_price"]).sum(),2))
print("Quarter revenue:")
print(f.groupby("quarter")["revenue"].sum().sort_index())
print("Top 3 departments:")
print(f.groupby("department")["revenue"].sum().sort_values(ascending=False).head(3))
'''

# Fill code cells and append a concise management summary.
for idx, source in code.items():
    if idx < len(nb["cells"]):
        nb["cells"][idx]["source"] = source.strip().splitlines(True)
        nb["cells"][idx]["outputs"] = []
        nb["cells"][idx]["execution_count"] = None

summary = r'''## TASK 28: Захирлын 4 хариулт

1. **Найдвартай борлуулалт:** Нийт орлогыг цэвэр `sales_clean.csv` дээр тооцно. Аудит хүснэгт нь түүхий мөрөөс цэвэр fact хүртэлх алдагдлыг харуулна.
2. **Хамгийн их нөлөө:** Uлирал, сар, category, department хэмжигдэхүүнээр roll-up/pivot хийснээр тэргүүлэгч сегмент тодорхойлогдоно.
3. **Ердийн бус зүйл:** Binomial z оноолтоор exception-нүүдийг салбар-сар-бараа түвшинд шалгана.
4. **Хамт худалдан авалт:** Apriori/lift, Цагаан сар ба Оюутны context-сегментээс cross-sell боломжийг тодорхойлно.

**3 санал**
- Нийлүүлэлтийг exception болон Цагаан сарын эрэлтээр урьдчилан бэлтгэнэ.
- Пиво-Чипс, Мах-Төмс зэрэг өндөр lift дүрмүүдээр promo хөтөлбөр явуулна.
- Гурил-Өндөг, Мах-Төмс зэрэг cross-sell багц болон кассын хаяглалтыг ашиглана.

**Рефлекс:** Хамгийн их мэдээлэл алдагдсан үндсэн үе шат нь ognoo/qty/unit_price-хоосон мөрүүд болон утгын mismatch хэрэгжилт юм.
'''
nb["cells"] = [c for c in nb["cells"] if c.get("id") != "task28-summary"]
nb["cells"].append({
    "cell_type":"markdown",
    "id":"task28-summary",
    "metadata":{},
    "source":summary.strip().splitlines(True),
})

p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook updated:", p)
