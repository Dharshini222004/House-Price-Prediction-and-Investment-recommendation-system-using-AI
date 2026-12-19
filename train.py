import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("bengaluru_house_prices.csv")
df = df[["location", "size", "total_sqft", "bath", "price"]].dropna()
df["bhk"] = df["size"].str.extract(r"(\d+)").astype(int)


def to_num(x):
    try:
        return float(x)
    except:
        if "-" in str(x):
            a, b = str(x).split("-")[:2]
            try:
                return (float(a) + float(b)) / 2
            except:
                return None
        return None


df["total_sqft"] = df["total_sqft"].apply(to_num)
df = df.dropna()
df = df[df["total_sqft"] / df["bhk"] >= 300]
df["location"] = df["location"].str.strip()

counts = df["location"].value_counts()
df["location"] = df["location"].apply(lambda x: x if counts[x] > 10 else "other")
df["price_per_sqft"] = df["price"] * 100000 / df["total_sqft"]


def remove_pps_outliers(d):
    parts = []
    for loc, sub in d.groupby("location"):
        m, s = sub["price_per_sqft"].mean(), sub["price_per_sqft"].std()
        parts.append(sub[(sub["price_per_sqft"] > m - s) &
                         (sub["price_per_sqft"] <= m + s)])
    return pd.concat(parts)


def remove_bhk_outliers(d):
    exclude = []
    for loc, loc_df in d.groupby("location"):
        stats = {}
        for bhk, bdf in loc_df.groupby("bhk"):
            stats[bhk] = (bdf["price_per_sqft"].mean(), len(bdf))
        for bhk, bdf in loc_df.groupby("bhk"):
            s = stats.get(bhk - 1)
            if s and s[1] > 5:
                exclude.extend(bdf[bdf["price_per_sqft"] < s[0]].index)
    return d.drop(exclude)


df = remove_pps_outliers(df)
df = remove_bhk_outliers(df)
df = df[df["bath"] < df["bhk"] + 2]
print("Rows after cleaning:", len(df))

df.to_csv("clean_data.csv", index=False)

X = pd.get_dummies(df[["location", "total_sqft", "bath", "bhk"]])
y = df["price"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)

model = LinearRegression()
model.fit(Xtr, ytr)
print("R2 score:", round(model.score(Xte, yte), 3))

joblib.dump(model, "model.pkl", compress=3)
joblib.dump(list(X.columns), "columns.pkl")