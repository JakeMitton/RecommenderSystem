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
content_df.to_csv("game_features.csv", index=False)

pd.Series(failed_ids).to_csv("failed_ids.csv", index=False, header=["appid"])
pd.Series(invalid_ids).to_csv("invalid_ids.csv", index=False, header=["appid"])

print(f"\nDone.")
print(f"  Collected: {len(records)} games")
print(f"  Failed (retry): {len(failed_ids)}")
print(f"  Invalid/non-game (drop): {len(invalid_ids)}")

print("Running Sanity Checks on collected data:")
print(df.shape)
print(df.head())
print(df.isnull().sum())