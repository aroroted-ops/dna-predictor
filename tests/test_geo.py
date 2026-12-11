"""Location: postcode lookup (ONSPD and slim formats), per-appointment distance, travel time, area export."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna import geo  # noqa: E402
from dna.model.explain import reason_text  # noqa: E402


def test_normalise_postcode():
    s = pd.Series(["ls29jt", " LS2 9JT ", "LS29JT", "SW1A1AA", "not a postcode", None, "BFPO 123"])
    out = [None if pd.isna(v) else v for v in geo.normalise_postcode(s)]
    assert out == ["LS2 9JT", "LS2 9JT", "LS2 9JT", "SW1A 1AA", None, None, None]


def test_haversine_known_distance():
    # London (51.5074, -0.1278) to Leeds (53.8008, -1.5491) is about 272 km in a straight line
    assert geo.haversine_km(51.5074, -0.1278, 53.8008, -1.5491) == pytest.approx(272, abs=3)
    assert geo.haversine_km(53.0, -1.4, 53.0, -1.4) == pytest.approx(0)


def test_drive_estimate_rises_with_distance():
    m = geo.estimate_drive_minutes([0, 5, 20, 60])
    assert list(m) == sorted(m) and m[0] == geo.PARK_MIN


def test_onspd_format_deciles_per_nation(tmp_path):
    rows = [  # England ranks 1..1000, Wales ranks 1..100; a postcode with no grid reference
        ("LS2 9JT", 53.80, -1.55, "E92000001", 1, "E01000001"),
        ("LS6 1AA", 53.82, -1.57, "E92000001", 1000, "E01000002"),
        ("LS7 2BB", 53.83, -1.53, "E92000001", 501, "E01000003"),
        ("CF10 1AA", 51.48, -3.18, "W92000004", 100, "W01000001"),
        ("CF11 9ZZ", 51.47, -3.20, "W92000004", 5, "W01000002"),
        ("ZZ99 9ZZ", 99.999999, 0.0, "E92000001", 300, ""),
    ]
    pd.DataFrame(rows, columns=["pcds", "lat", "long", "ctry", "imd", "lsoa21"]).to_csv(tmp_path / "onspd.csv", index=False)
    lk = geo.load_postcode_lookup(tmp_path / "onspd.csv", wanted={"LS2 9JT", "LS6 1AA", "LS7 2BB", "CF10 1AA",
                                                                  "CF11 9ZZ", "ZZ99 9ZZ"}).set_index("postcode")
    assert lk.loc["LS2 9JT", "imd_decile"] == 1          # most deprived in England
    assert lk.loc["LS6 1AA", "imd_decile"] == 10
    assert lk.loc["LS7 2BB", "imd_decile"] == 6          # 501 of 1000
    assert lk.loc["CF10 1AA", "imd_decile"] == 10        # Wales ranked within Wales, not against England
    assert lk.loc["CF11 9ZZ", "imd_decile"] == 1
    assert np.isnan(lk.loc["ZZ99 9ZZ", "latitude"])      # 99.999999 = no grid reference
    assert lk.loc["LS2 9JT", "lsoa_code"] == "E01000001"


def test_only_wanted_postcodes_kept(tmp_path):
    pd.DataFrame({"postcode": ["AB1 2CD", "AB1 2CE"], "latitude": [57.1, 57.2], "longitude": [-2.1, -2.2]}).to_csv(
        tmp_path / "slim.csv", index=False)
    lk = geo.load_postcode_lookup(tmp_path / "slim.csv", wanted={"AB1 2CD"})
    assert lk["postcode"].tolist() == ["AB1 2CD"] and lk["imd_decile"].isna().all()


def test_wrong_lookup_format_is_explained(tmp_path):
    pd.DataFrame({"pc": ["AB1 2CD"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="expected ONSPD columns"):
        geo.load_postcode_lookup(tmp_path / "bad.csv")


def _appts():
    # one patient booked at two sites: the distance must differ by site
    return pd.DataFrame({
        "latitude": [53.0, 53.0, np.nan], "longitude": [-1.4, -1.4, np.nan],
        "site_latitude": [53.0, 53.09, 53.0], "site_longitude": [-1.4, -1.4, -1.4],
        "distance_km": [7.0, 7.0, 4.2], "postcode_district": ["ZZ1", "ZZ1", "ZZ9"],
        "site_code": ["S1", "S2", "S1"]})


def test_distance_per_appointment_and_fallback():
    g = geo.appointment_geography(_appts())
    assert g["distance_km"].iloc[0] == 0.0 and g["distance_km"].iloc[1] == pytest.approx(10.0, abs=0.1)
    assert g["distance_source"].tolist() == ["postcode", "postcode", "extract"]
    assert g["distance_km"].iloc[2] == 4.2                # postcode unknown: the extract's figure is kept
    assert g["travel_minutes"].notna().all() and g["public_transport_minutes"].isna().all()


def test_trust_travel_times_win():
    tt = pd.DataFrame({"postcode_district": ["ZZ1"], "site_code": ["S2"], "drive_minutes": [41.0],
                       "public_transport_minutes": [75.0]})
    g = geo.appointment_geography(_appts(), tt)
    assert g["travel_minutes"].iloc[1] == 41 and g["public_transport_minutes"].iloc[1] == 75
    assert g["travel_minutes"].iloc[0] == geo.estimate_drive_minutes([0.0])[0]   # no row: estimate


def test_reason_names_site_and_time():
    r = pd.Series({"distance_km": 23.4, "site_name": "Northside Community Hospital", "travel_minutes": 38.0,
                   "public_transport_minutes": np.nan})
    assert reason_text("travel", r) == "lives 23 km from Northside Community Hospital (about 38 min by car)"
    r["public_transport_minutes"] = 70.0
    assert "70 min by public transport" in reason_text("travel", r)
    assert reason_text("travel", pd.Series({"distance_km": 5.0})) == "lives 5 km from the site"


def test_pipeline_geography_end_to_end(tmp_path):
    from dna.db import Warehouse
    from dna.generate_synthetic import generate
    from dna.pipeline import Config, run
    generate(tmp_path / "raw", n_appointments=6_000, seed=3, upcoming_days=0)
    db = f"sqlite:///{tmp_path / 'wh.db'}"
    run(Config(source_dir=str(tmp_path / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(tmp_path / "rep")), log=lambda *_: None)
    wh = Warehouse(db)
    f = wh.read("mart", "dna_features")
    assert (f["distance_source"] == "postcode").mean() > 0.95
    p = wh.read("clean", "patients")
    assert "postcode" in set(p["deprivation_source"].dropna())          # blanks filled from the lookup
    assert wh.read("clean", "clinics")["site_latitude"].notna().all()
    # a patient seen at two sites gets two different distances
    f["distance_km"] = pd.to_numeric(f["distance_km"])
    multi = f.groupby("patient_id")["site_code"].nunique()
    pid = multi[multi > 1].index[0]
    assert f.loc[f["patient_id"] == pid].groupby("site_code")["distance_km"].first().nunique() > 1


def test_pipeline_without_lookup_falls_back(tmp_path):
    import json
    from dna.db import Warehouse
    from dna.generate_synthetic import generate
    from dna.pipeline import Config, run
    generate(tmp_path / "raw", n_appointments=3_000, seed=4, upcoming_days=0)
    (tmp_path / "raw" / "postcode_lookup.csv").unlink()
    run(Config(source_dir=str(tmp_path / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"),
               db_url=f"sqlite:///{tmp_path / 'wh.db'}", report_dir=str(tmp_path / "rep")), log=lambda *_: None)
    f = Warehouse(f"sqlite:///{tmp_path / 'wh.db'}").read("mart", "dna_features")
    assert set(f["distance_source"].dropna()) == {"extract"}
    assert json.load(open(ROOT / "mappings/trust_template.json"))["geo"]["postcode_lookup"]


def test_area_export_suppresses_small_numbers(tmp_path):
    from dna.dashboard.export import fact_area
    from dna.db import Warehouse
    from dna.generate_synthetic import generate
    from dna.pipeline import Config, run
    generate(tmp_path / "raw", n_appointments=4_000, seed=5, upcoming_days=0)
    db = f"sqlite:///{tmp_path / 'wh.db'}"
    run(Config(source_dir=str(tmp_path / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(tmp_path / "rep")), log=lambda *_: None)
    a = fact_area(Warehouse(db))
    assert (a["appointments"] >= 10).all()
    shown = a.loc[a["suppressed"] == 0, "dnas"]
    assert ((shown == 0) | (shown >= 8)).all()
    assert a.loc[a["suppressed"] == 1, "dnas"].isna().all()
    assert {"latitude", "longitude"} <= set(a.columns) and "postcode" not in a.columns
