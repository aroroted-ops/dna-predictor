"""Location: postcode lookup, distance from the patient to the site they are booked at, travel time.

Postcode lookup
    Either the ONS Postcode Directory (ONSPD, free, about 2.7 million rows; columns `pcds`, `lat`,
    `long`, `ctry`, `imd`, `lsoa21`/`lsoa11`), or a slim file with `postcode`, `latitude`, `longitude`
    and optionally `lsoa_code`, `imd_decile`. The file stays on the trust's own storage: nothing is
    sent to an online service. Only the postcodes that appear in the extract are kept in memory.

Deprivation
    ONSPD gives each postcode the deprivation *rank* of its small area (LSOA) in its own nation's index
    (IMD in England, WIMD, SIMD, NIMDM). Rank 1 is the most deprived. The decile is worked out within
    each nation from the largest rank in the file, so decile 1 = most deprived 10% of that nation.

Distance and travel time
    Straight-line (great-circle) distance between postcode centroids, per appointment, to the site of the
    clinic actually booked. Drive time is an estimate (road distance about 1.3 x straight line, slower in
    town); a trust can supply real drive and public transport times per postcode district and site
    (for example from the DfT journey time statistics or its own routing tool), which then win.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

POSTCODE_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]? [0-9][A-Z]{2}$")
EARTH_RADIUS_KM = 6371.0088
ROAD_FACTOR = 1.3          # typical UK road-network detour over straight line
URBAN_KM, URBAN_KMH, RURAL_KMH, PARK_MIN = 8.0, 25.0, 55.0, 5.0
ONSPD_LSOA = ("lsoa21", "lsoa11")


def normalise_postcode(s: pd.Series) -> pd.Series:
    """'ab12cd' / 'AB1 2CD ' / 'AB12CD' -> 'AB1 2CD'; anything that is not a postcode -> None."""
    pc = s.fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    pc = pc.where(pc.str.len() < 5, pc.str[:-3] + " " + pc.str[-3:])
    return pc.where(pc.str.match(POSTCODE_RE), None)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def estimate_drive_minutes(km) -> np.ndarray:
    """Door-to-door drive estimate from straight-line km. A planning estimate, not a route."""
    road = np.asarray(km, dtype=float) * ROAD_FACTOR
    urban = np.minimum(road, URBAN_KM)
    return np.round(PARK_MIN + urban / URBAN_KMH * 60 + (road - urban) / RURAL_KMH * 60)


def resolve(path: str | None, source_dir: str | Path) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = Path(source_dir) / p
    return p


def load_postcode_lookup(path: str | Path, wanted: set[str] | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    """Return postcode, latitude, longitude, lsoa_code, imd_decile, country for the `wanted` postcodes."""
    path = Path(path)
    head = pd.read_csv(path, nrows=0, dtype=str)
    cols = {c.lower(): c for c in head.columns}
    onspd = {"pcds", "lat", "long"} <= set(cols)
    if not onspd and not {"postcode", "latitude", "longitude"} <= set(cols):
        raise ValueError(f"{path.name}: expected ONSPD columns (pcds, lat, long) or postcode, latitude, longitude; "
                         f"found {list(head.columns)[:12]}")
    if onspd:
        lsoa = next((cols[c] for c in ONSPD_LSOA if c in cols), None)
        use = [cols[c] for c in ("pcds", "lat", "long", "ctry", "imd") if c in cols] + ([lsoa] if lsoa else [])
        rename = {cols["pcds"]: "postcode", cols["lat"]: "latitude", cols["long"]: "longitude"}
        rename.update({cols[c]: c for c in ("ctry", "imd") if c in cols})
        if lsoa:
            rename[lsoa] = "lsoa_code"
    else:
        use = [cols[c] for c in ("postcode", "latitude", "longitude", "lsoa_code", "imd_decile", "country") if c in cols]
        rename = {cols[c]: c for c in ("postcode", "latitude", "longitude", "lsoa_code", "imd_decile", "country")
                  if c in cols}

    parts, max_rank = [], {}
    for chunk in pd.read_csv(path, usecols=use, dtype=str, chunksize=chunksize, keep_default_na=False):
        chunk = chunk.rename(columns=rename)
        if onspd and "imd" in chunk:  # nation sizes come from the whole file, before filtering
            r = pd.to_numeric(chunk["imd"], errors="coerce")
            for ctry, m in r.groupby(chunk.get("ctry", pd.Series("ALL", index=chunk.index))).max().items():
                if pd.notna(m):
                    max_rank[ctry] = max(max_rank.get(ctry, 0), m)
        chunk["postcode"] = normalise_postcode(chunk["postcode"])
        if wanted is not None:
            chunk = chunk[chunk["postcode"].isin(wanted)]
        parts.append(chunk)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["postcode"])
    out = out.dropna(subset=["postcode"]).drop_duplicates("postcode")

    for c in ("latitude", "longitude"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    # ONSPD marks postcodes with no grid reference as 99.999999 / 0.000000
    bad = ~out["latitude"].between(49, 61) | ~out["longitude"].between(-9, 2.5)
    out.loc[bad, ["latitude", "longitude"]] = np.nan

    if onspd and "imd" in out:
        rank = pd.to_numeric(out["imd"], errors="coerce")
        n = out.get("ctry", pd.Series("ALL", index=out.index)).map(max_rank)
        out["imd_decile"] = np.ceil(rank / n * 10).clip(1, 10)
    if "imd_decile" in out:
        d = pd.to_numeric(out["imd_decile"], errors="coerce")
        out["imd_decile"] = d.where(d.between(1, 10) & (d == d.round())).astype("Int64")
    else:
        out["imd_decile"] = pd.array([pd.NA] * len(out), dtype="Int64")
    if "ctry" in out:
        out["country"] = out["ctry"]
    for c in ("lsoa_code", "country"):
        if c not in out:
            out[c] = None
        out[c] = out[c].replace("", None)
    return out[["postcode", "latitude", "longitude", "lsoa_code", "imd_decile", "country"]]


def load_travel_times(path: str | Path) -> pd.DataFrame:
    """Optional trust-supplied times: postcode_district, site_code, drive_minutes, public_transport_minutes."""
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t.columns = [c.strip().lower() for c in t.columns]
    need = {"postcode_district", "site_code"}
    if not need <= set(t.columns):
        raise ValueError(f"{Path(path).name}: needs columns {sorted(need)} plus drive_minutes and/or "
                         "public_transport_minutes")
    t["postcode_district"] = t["postcode_district"].str.upper().str.strip()
    t["site_code"] = t["site_code"].str.strip()
    for c in ("drive_minutes", "public_transport_minutes"):
        t[c] = pd.to_numeric(t[c], errors="coerce") if c in t else np.nan
        t[c] = t[c].where(t[c].between(0, 600))
    return t[["postcode_district", "site_code", "drive_minutes", "public_transport_minutes"]].drop_duplicates(
        ["postcode_district", "site_code"])


def appointment_geography(t: pd.DataFrame, travel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-appointment distance and travel time. `t` holds patient latitude/longitude, the clinic's
    site_latitude/site_longitude, the supplied distance_km, postcode_district and site_code.

    distance_km     computed from postcodes where both ends are known, else the extract's own figure
    distance_source "postcode" | "extract" | None
    travel_minutes  trust-supplied drive time, else an estimate from distance
    public_transport_minutes  only when the trust supplies it
    """
    t = t.copy()
    have = ["latitude", "longitude", "site_latitude", "site_longitude"]
    for c in have:
        if c not in t:
            t[c] = np.nan
        t[c] = pd.to_numeric(t[c], errors="coerce")
    computed = pd.Series(haversine_km(t["latitude"], t["longitude"], t["site_latitude"], t["site_longitude"]),
                         index=t.index).round(1)
    supplied = pd.to_numeric(t.get("distance_km"), errors="coerce")
    t["distance_source"] = np.select([computed.notna(), supplied.notna()], ["postcode", "extract"], None)
    t["distance_km"] = computed.where(computed.notna(), supplied)
    t["travel_minutes"] = pd.Series(estimate_drive_minutes(t["distance_km"]), index=t.index)
    t["public_transport_minutes"] = np.nan
    if travel is not None and len(travel) and "postcode_district" in t:
        m = t[["postcode_district", "site_code"]].merge(travel, on=["postcode_district", "site_code"], how="left")
        m.index = t.index
        t["travel_minutes"] = m["drive_minutes"].where(m["drive_minutes"].notna(), t["travel_minutes"])
        t["public_transport_minutes"] = m["public_transport_minutes"]
    return t.drop(columns=[c for c in have if c in t])
