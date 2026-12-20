"""Ham dung chung cho tieu luan Clean-Label & Eco-Label."""
import json
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
HEADERS = {"User-Agent": "Nhom08-TieuLuan/1.0 (khanhvo.31250124037@st.ueh.edu.vn)"}  # SUA email
OFF_URL = "https://world.openfoodfacts.org/api/v2/search"
FIELDS = ("code,product_name,countries_tags,labels_tags,nutriscore_grade,nutriscore_score,"
          "ecoscore_grade,ecoscore_score,environmental_score_grade,environmental_score_score,"
          "nova_group,additives_n,nutriments,unique_scans_n")
WB_CODES = {"NY.GDP.PCAP.CD": "gdp_pcap", "NE.CON.PRVT.PC.KD": "cons_pc",
            "SP.URB.TOTL.IN.ZS": "urban_pct", "IT.NET.USER.ZS": "internet_pct"}
GRADE_NUM = {"a-plus": 6, "a": 5, "b": 4, "c": 3, "d": 2, "e": 1, "f": 0}


def get_json(url, params=None, retries=6, wait=15):
    """Goi API, thu lai co tang thoi gian cho khi gap loi (429, 503, mang)."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=120)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as err:
            print(f"Lan {attempt}/{retries} loi: {str(err)[:70]}")
            time.sleep(wait * attempt)
    raise RuntimeError(f"Khong lay duoc {url}")


def fetch_off_page(country, category, page=1):
    """Lay mot trang (100 san pham) cua mot cap nuoc - nganh hang."""
    params = {"countries_tags": f"en:{country}", "categories_tags": f"en:{category}",
              "sort_by": "unique_scans_n", "page": page, "page_size": 100,
              "fields": FIELDS}
    data = get_json(OFF_URL, params)
    time.sleep(6.5)  # gioi han cua Open Food Facts: 10 luot tim kiem moi phut
    return [{**p, "country": country, "category": category} for p in data.get("products", [])]


def fetch_off_all(countries, categories, pages=1, out_dir="data/raw/parts"):
    """Lay moi cap nuoc - nganh hang; cap nao loi thi bo qua, ghi lai va di tiep."""
    os.makedirs(out_dir, exist_ok=True)
    failed = []
    for c in countries:
        for cat in categories:
            for p in range(1, pages + 1):
                path = os.path.join(out_dir, f"{c}_{cat}_p{p}.json")
                if os.path.exists(path):
                    continue  # da lay roi
                try:
                    rows = fetch_off_page(c, cat, p)
                except RuntimeError as err:
                    print("BO QUA", c, cat, p)
                    failed.append((c, cat, p))
                    time.sleep(60)
                    break
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(rows, f, ensure_ascii=False)
                print(c, cat, p, len(rows))
                if len(rows) < 100:
                    break  # het du lieu cho cap nay
    print("Cap that bai:", failed)
    return failed


def load_off_parts(out_dir="data/raw/parts"):
    """Gop cac tep trang thanh mot DataFrame."""
    rows = []
    for name in sorted(os.listdir(out_dir)):
        with open(os.path.join(out_dir, name), encoding="utf-8") as f:
            rows += json.load(f)
    return pd.DataFrame(rows)


def fetch_wb(iso3, indicator):
    """Gia tri gan nhat co du lieu (mrnev=1) cua mot chi so World Bank."""
    url = f"https://api.worldbank.org/v2/country/{iso3}/indicator/{indicator}"
    data = get_json(url, {"format": "json", "mrnev": 1})
    row = data[1][0] if len(data) > 1 and data[1] else {}
    return {"iso3": iso3, "indicator": indicator, "year": row.get("date"), "value": row.get("value")}


def fetch_wb_all(iso_list):
    """Bang dai: moi dong la mot cap (nuoc, chi so), kem nam cua gia tri."""
    rows = []
    for iso in iso_list:
        for code in WB_CODES:
            rows.append(fetch_wb(iso, code))
            time.sleep(0.5)
    return pd.DataFrame(rows)


def today_tag():
    """Ngay hom nay dang YYYY-MM-DD de dat ten tep du lieu tho."""
    return date.today().isoformat()

# ---------- Lam sach (notebook 02) ----------
def log_step(log, step, action, reason, before, after):
    """Ghi mot dong vao nhat ky lam sach (so dong truoc va sau)."""
    log.append({"Buoc": step, "Thao tac": action, "Ly do": reason,
                "So dong truoc": before, "So dong sau": after})


def flatten_off(df):
    """Tach nutriments va danh sach nhan thanh cot thuong."""
    out = df.copy()
    nut = out["nutriments"].apply(lambda d: d if isinstance(d, dict) else {})
    for new, key in {"sugars_100g": "sugars_100g", "sat_fat_100g": "saturated-fat_100g",
                     "salt_100g": "salt_100g", "energy_kcal_100g": "energy-kcal_100g",
                     "fat_100g": "fat_100g", "proteins_100g": "proteins_100g"}.items():
        out[new] = pd.to_numeric(nut.apply(lambda d, k=key: d.get(k)), errors="coerce")
    out["labels"] = out["labels_tags"].apply(lambda t: "|".join(t) if isinstance(t, list) else "")
    return out.drop(columns=["nutriments", "labels_tags", "countries_tags"], errors="ignore")


def has_tag(labels, tag):
    """True neu chuoi nhan (noi bang '|') chua dung nhan nay, khong so khop mot phan."""
    return tag in str(labels).split("|")


def grade_flag(series, good):
    """1.0 neu hang nam trong `good`, 0.0 neu khong, NaN neu khong co hang hop le."""
    g = series.astype("string").str.lower()
    valid = g.isin(list(GRADE_NUM)).fillna(False).to_numpy(dtype=bool)
    flag = g.isin(good).fillna(False).to_numpy(dtype=float)
    return pd.Series(np.where(valid, flag, np.nan), index=series.index)


def merge_world_bank(df, wb_long, iso_map):
    """Ghep 4 chi so World Bank vao bang san pham theo ma nuoc ISO3."""
    wide = wb_long.pivot(index="iso3", columns="indicator", values="value").rename(columns=WB_CODES)
    wide = wide.reset_index()
    return df.assign(iso3=df["country"].map(iso_map)).merge(wide, on="iso3", how="left", validate="m:1")


def make_high_demand(df):
    """1 neu unique_scans_n nam trong top 25% cua cung nganh hang."""
    q75 = df.groupby("category")["unique_scans_n"].transform(lambda s: s.quantile(0.75))
    return (df["unique_scans_n"] >= q75).astype(int)

# ---------- Mo hinh (notebook 04) ----------
FEATURES_NUM = ["nutriscore_score", "nova_group", "additives_n", "sugars_100g", "sat_fat_100g",
                "salt_100g", "energy_kcal_100g", "is_organic", "is_vegan", "no_additives",
                "gdp_pcap", "cons_pc", "urban_pct", "internet_pct"]
FEATURES_CAT = ["category", "market_group"]


def _prep(num_cols, cat_cols):
    """Dien thieu theo trung vi, chuan hoa so, ma hoa one-hot cho cot chu."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat_cols)])


def split_by_code(df, test_size=0.2):
    """Chia train/test sao cho mot ma vach khong nam o ca hai tap."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    return next(gss.split(df, groups=df["code"]))


def eval_classifiers(df, num_cols, cat_cols):
    """So sanh 3 mo hinh phan lop; tra ve bang Precision/Recall/F1 tren tap test."""
    tr, te = split_by_code(df)
    X, y = df[num_cols + cat_cols], df["high_demand"]
    models = {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
              "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                      random_state=RANDOM_STATE),
              "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                      min_samples_leaf=3, random_state=RANDOM_STATE,
                                                      n_jobs=-1)}
    rows, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("prep", _prep(num_cols, cat_cols)), ("model", m)])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        pred = pipe.predict(X.iloc[te])
        rows.append({"Mo hinh": name,
                     "Precision": precision_score(y.iloc[te], pred, zero_division=0),
                     "Recall": recall_score(y.iloc[te], pred, zero_division=0),
                     "F1": f1_score(y.iloc[te], pred, zero_division=0)})
        fitted[name] = pipe
    return pd.DataFrame(rows).round(3), fitted, (X.iloc[te], y.iloc[te])


def top_importance(pipe, X_test, y_test, n=10):
    """Do quan trong bien bang permutation_importance (F1) tren tap test."""
    r = permutation_importance(pipe, X_test, y_test, n_repeats=10, scoring="f1",
                               random_state=RANDOM_STATE)
    return (pd.Series(r.importances_mean, index=X_test.columns)
            .sort_values(ascending=False).head(n).round(4))


CLUSTER_COLS = ["nutri_num", "eco_num", "nova_group", "additives_n", "sugars_100g",
                "sat_fat_100g", "log_demand"]


def scan_k(df, cols=CLUSTER_COLS, k_range=range(2, 9)):
    """Elbow (inertia) va Silhouette cho tung k."""
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).round(3)


def fit_clusters(df, k, cols=CLUSTER_COLS):
    """Gan nhan cum va tra bang chan dung (trung binh moi bien, so phan tu)."""
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))
    labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
    out = df.assign(cluster=labels)
    prof = out.groupby("cluster")[cols].mean().round(2)
    prof.insert(0, "n", out.groupby("cluster").size())
    return out, prof
