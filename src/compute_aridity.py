"""
compute_aridity.py
-------------------
Run this from your project root: python src/compute_aridity.py

Loads tmax, tmin, ppt, aet (monthly) -> computes PET (Hargreaves method)
-> computes AI = ppt / PET (UNEP standard) -> classifies
-> saves both monthly and annual results.
"""

import numpy as np
import pandas as pd

# --- EDIT THIS: representative latitude for western Rajasthan ---
LATITUDE_DEG = 26.5  # ~Jodhpur area; change if your region differs

DAYS_IN_MONTH = {1:31,2:28,3:31,4:30,5:31,6:30,7:31,8:31,9:30,10:31,11:30,12:31}


def hargreaves_et0_daily(tmax, tmin, latitude_deg, month):
    """Hargreaves PET (mm/day) for a given month, using FAO-56 solar geometry."""
    tmean = (tmax + tmin) / 2.0
    doy = {1:17,2:47,3:75,4:105,5:135,6:162,7:198,8:228,9:258,10:288,11:318,12:344}[month]

    phi = np.radians(latitude_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    decl = 0.4093 * np.sin(2 * np.pi * doy / 365 - 1.405)
    cos_omega = np.clip(-np.tan(phi) * np.tan(decl), -1, 1)
    omega = np.arccos(cos_omega)

    Gsc = 0.0820  # MJ m-2 min-1
    Ra_MJ = (24*60/np.pi) * Gsc * dr * (
        omega*np.sin(phi)*np.sin(decl) + np.cos(phi)*np.cos(decl)*np.sin(omega)
    )
    Ra_mm = 0.408 * Ra_MJ  # convert to mm/day equivalent

    et0 = 0.0023 * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0)) * Ra_mm
    return max(et0, 0)


def classify_aridity(ai):
    if pd.isna(ai): return "Unknown"
    if ai < 0.05: return "Hyper-Arid"
    if ai < 0.20: return "Arid"
    if ai < 0.50: return "Semi-Arid"
    if ai < 0.65: return "Dry Sub-Humid"
    return "Humid"


def main():
    tmax = pd.read_csv("data/tmax_rajasthan_1990_2024.csv")
    tmin = pd.read_csv("data/tmin_rajasthan_1990_2024.csv")
    ppt  = pd.read_csv("data/ppt_rajasthan_1990_2024.csv")
    aet  = pd.read_csv("data/aet_rajasthan_1990_2024.csv")

    df = tmax.merge(tmin[["time","tmin"]], on="time") \
              .merge(ppt[["time","ppt"]], on="time") \
              .merge(aet[["time","aet"]], on="time")

    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month

    df["pet_daily"] = df.apply(
        lambda r: hargreaves_et0_daily(r["tmax"], r["tmin"], LATITUDE_DEG, r["month"]), axis=1
    )
    df["pet_monthly"] = df.apply(lambda r: r["pet_daily"] * DAYS_IN_MONTH[r["month"]], axis=1)

    # --- Monthly AI (UNEP standard: AI = P / PET) ---
    df["AI"] = df["ppt"] / df["pet_monthly"]
    df["Aridity_Class"] = df["AI"].apply(classify_aridity)

    df.to_csv("data/aridity_index_monthly.csv", index=False)
    print("=== MONTHLY (first 15 rows) ===")
    print(df[["time","tmax","tmin","ppt","aet","pet_monthly","AI","Aridity_Class"]].head(15))
    print("\nSaved -> data/aridity_index_monthly.csv")

    # --- Annual AI (one value per year, for trend analysis) ---
    annual = df.groupby("year").agg(
        ppt_annual=("ppt", "sum"),
        pet_annual=("pet_monthly", "sum"),
        aet_annual=("aet", "sum"),
    ).reset_index()
    annual["AI"] = annual["ppt_annual"] / annual["pet_annual"]
    annual["Aridity_Class"] = annual["AI"].apply(classify_aridity)

    annual.to_csv("data/aridity_index_annual.csv", index=False)
    print("\n=== ANNUAL (first 15 rows) ===")
    print(annual.head(15))
    print("\nSaved -> data/aridity_index_annual.csv")


if __name__ == "__main__":
    main()