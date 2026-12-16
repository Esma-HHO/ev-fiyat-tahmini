from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
NUM = ["net_sqm", "rooms", "halls", "building_age", "bathroom_count", "is_in_complex"]
CAT = ["district", "neighborhood"]


def load_data():
    df = pd.read_csv(DATA / "istanbul.csv").drop_duplicates("listing_id")
    df = df.query("20 <= net_sqm <= 350 and rooms <= 8 and halls <= 2 and building_age <= 100 and 500000 <= price <= 100000000").copy()
    df = df[df.bathroom_count.fillna(1).between(1, 6)]
    df["neighborhood"] = df.district + " / " + df.neighborhood
    return df[NUM + CAT], df.price


def build_preprocessor():
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", min_frequency=5))
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])
