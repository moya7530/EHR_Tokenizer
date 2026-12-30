"""Minimal MEDS event table for ACES task extraction from the MIMIC-IV v2.2 admissions table.

Only the events that the task predicates need are emitted (one row per event):
  ADMISSION//<admission_type>   at admissions.admittime
  DISCHARGE//<discharge_location> at admissions.dischtime   (survivors only)
  DEATH                          at admissions.deathtime     (in-hospital deaths;
                                                              falls back to dischtime)
For in-hospital deaths no DISCHARGE row is written, so that `start -> discharge_or_death`
always terminates on the death event itself.

Usage: python -m ehrfm.downstream.build_minimal_meds <admissions.csv.gz> <out.parquet>
"""
import sys
import polars as pl

src, out = sys.argv[1], sys.argv[2]
adm = pl.read_csv(src, infer_schema_length=0).select(
    pl.col("subject_id").cast(pl.Int64),
    pl.col("hadm_id").cast(pl.Int64),
    pl.col("admittime").str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us"),
    pl.col("dischtime").str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us"),
    pl.col("deathtime").str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False),
    pl.col("admission_type"),
    pl.col("discharge_location"),
    pl.col("hospital_expire_flag").cast(pl.Int8),
)
died = (pl.col("hospital_expire_flag") == 1) | pl.col("deathtime").is_not_null()
admit = adm.select("subject_id", "hadm_id", time=pl.col("admittime"),
                   code=pl.lit("ADMISSION//") + pl.col("admission_type").fill_null("UNK"))
disch = adm.filter(~died).select("subject_id", "hadm_id", time=pl.col("dischtime"),
                   code=pl.lit("DISCHARGE//") + pl.col("discharge_location").fill_null("UNK"))
death = adm.filter(died).select("subject_id", "hadm_id",
                   time=pl.coalesce("deathtime", "dischtime"), code=pl.lit("DEATH"))
ev = pl.concat([admit, disch, death]).with_columns(
    numeric_value=pl.lit(None, dtype=pl.Float32)).sort("subject_id", "time")
ev.write_parquet(out)
print(f"admissions={adm.height} patients={adm['subject_id'].n_unique()} "
      f"in-hospital deaths={adm.filter(died).height} events={ev.height} -> {out}")
