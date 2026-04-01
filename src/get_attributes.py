# =============================================================================
# Script Name: get_attributes.py
# Description: Fetches game features from the Steam Store API and encodes them
#              into a one-hot encoded feature matrix.
# Author: Jake Mitton
# Date: 2026
# =============================================================================
import pandas as pd
import numpy as np
import requests
import time # Need to be able to sleep cause of rate limits
import json
from pathlib import Path

df = pd.read_csv("../data/dataset.csv")
appids = df['appid'].unique().tolist()

CACHE_DIR = Path("steam_cache")
CACHE_DIR.mkdir(exist_ok=True)

FEATURES = ["genres", "categories", "platforms", "name", "type"]

def fetch_app_details(appid):
    cache_file = CACHE_DIR / f"{appid}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    
    url = f"https://store.steampowered.com/api/appdetails?appids={appid}"
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        cache_file.write_text(json.dumps(data))
        return data
    except Exception as e:
        print(f"  Error fetching {appid}: {e}")
        return None
    finally:
        time.sleep(1.2)

def extract_features(appid, raw):
    if raw is None:
        return None
    result = raw.get(str(appid), {})
    if not result.get("success"):
        return None
    data = result["data"]
    
    # skip non-games (DLC, soundtracks, etc.)
    if data.get("type") != "game":
        return None
    
    return {
        "appid": appid,
        "name": data.get("name"),
        "genres": [g["description"] for g in data.get("genres", [])],
        "categories": [c["description"] for c in data.get("categories", [])],
        "platforms": [p for p, supported in data.get("platforms", {}).items() if supported],
    }

def collect_features(appids):
    results = []
    failed_ids = []    # API errors — worth retrying
    invalid_ids = []   # success=False or non-game — drop these

    for i, appid in enumerate(appids):
        if i % 50 == 0:
            print(f"Progress: {i}/{len(appids)} | collected: {len(results)} | failed: {len(failed_ids)} | invalid: {len(invalid_ids)}")
        
        raw = fetch_app_details(appid)
        features = extract_features(appid, raw)
        
        if features:
            results.append(features)
        elif raw is None:
            failed_ids.append(appid)
        else:
            invalid_ids.append(appid)

    return results, failed_ids, invalid_ids

# --- run it ---
records, failed_ids, invalid_ids = collect_features(appids)

content_df = pd.DataFrame(records)
content_df.to_csv("../data/game_features_raw.csv", index=False)

pd.Series(failed_ids).to_csv("../data/failed_ids.csv", index=False, header=["appid"])
pd.Series(invalid_ids).to_csv("../data/invalid_ids.csv", index=False, header=["appid"])

print(f"\nDone.")
print(f"  Collected: {len(records)} games")
print(f"  Failed (retry): {len(failed_ids)}")
print(f"  Invalid/non-game (drop): {len(invalid_ids)}")

print("Running Sanity Checks on collected data:")
print(df.shape)
print(df.head())
print(df.isnull().sum())

# --- One-hot encode the features ---
def encode_features(content_df):
    # Explode and one-hot encode genres
    genres_dummies = content_df['genres'].explode().str.lower().str.replace(' ', '_').str.replace('&', '&')
    genres_dummies = pd.get_dummies(genres_dummies).groupby(level=0).max()
    genres_dummies.columns = ['genre_' + col for col in genres_dummies.columns]

    # Explode and one-hot encode categories
    cats_dummies = content_df['categories'].explode().str.lower().str.replace(' ', '_')
    cats_dummies = pd.get_dummies(cats_dummies).groupby(level=0).max()
    cats_dummies.columns = ['cat_' + col for col in cats_dummies.columns]

    # Explode and one-hot encode platforms
    platforms_dummies = content_df['platforms'].explode().str.lower()
    platforms_dummies = pd.get_dummies(platforms_dummies).groupby(level=0).max()

    # Combine all features with appid
    feature_matrix = pd.concat([content_df[['appid']], genres_dummies, cats_dummies, platforms_dummies], axis=1).fillna(0)
    return feature_matrix

feature_matrix = encode_features(content_df)
feature_matrix.to_csv("../data/game_features.csv", index=False)
print(f"Feature matrix shape: {feature_matrix.shape}")