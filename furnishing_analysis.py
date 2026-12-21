"""Does furnishing really add ~63% to rent per sqft in Dubai, or is it a location effect?

Usage: python furnishing_analysis.py dubai_properties.csv
Applies the same cleaning rules as the Power Query steps, then compares
furnished vs unfurnished rent per sqft overall and inside the same area.
"""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])

# --- cleaning (same rules as Power Query) ---
df = df[~df.Type.isin(["Residential Building", "Residential Floor", "Residential Plot", "Villa Compound"])]
df = df[(df.Rent > 5000) & (df.Rent <= 2_000_000)]
df = df[(df.Area_in_sqft >= 150) & (df.Area_in_sqft <= 20000)]
df = df[(df.Rent_per_sqft >= 5) & (df.Rent_per_sqft <= 700)]
df = df[df.Age_of_listing_in_days <= 365]
d = df[df.City == "Dubai"].copy()
print(f"Dubai listings after cleaning: {len(d):,}")


def premium(g):
    f = g[g.Furnishing == "Furnished"]
    u = g[g.Furnishing == "Unfurnished"]
    return (f.Rent.sum() / f.Area_in_sqft.sum()) / (u.Rent.sum() / u.Area_in_sqft.sum()) - 1


print(f"Overall furnished premium per sqft: {premium(d):.1%}")

# --- same-area comparison (areas with >= 30 listings of each type) ---
rows = []
for loc, g in d.groupby("Location"):
    nf = (g.Furnishing == "Furnished").sum()
    nu = (g.Furnishing == "Unfurnished").sum()
    if nf >= 30 and nu >= 30:
        rows.append((loc, nf, nu, premium(g), len(g)))
r = pd.DataFrame(rows, columns=["area", "n_furnished", "n_unfurnished", "premium", "n"])
print(f"Areas compared: {len(r)} ({r.n.sum():,} listings)")
print(f"Median within-area premium: {r.premium.median():.1%}")
print(f"Share of areas with a positive premium: {(r.premium > 0).mean():.1%}")

# --- area fixed effect: demean log(rent per sqft) and furnished flag inside each area ---
d["log_psf"] = np.log(d.Rent_per_sqft)
d["furnished"] = (d.Furnishing == "Furnished").astype(int)
dd = d[d.Location.isin(r.area)].copy()
for c in ["log_psf", "furnished"]:
    dd[c + "_dm"] = dd[c] - dd.groupby("Location")[c].transform("mean")
beta = (dd.furnished_dm * dd.log_psf_dm).sum() / (dd.furnished_dm ** 2).sum()
print(f"Furnished effect after controlling for area: {np.exp(beta) - 1:.1%}")
