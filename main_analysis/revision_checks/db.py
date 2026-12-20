# Database connections; credentials come from PG* environment variables
import os
import re
from pathlib import Path

import pandas as pd
import psycopg2

ROOT = Path(__file__).resolve().parents[1]
_R_CONFIG = {
    "MIMIC": ROOT / "1_mimic_preprocessing" / "config" / "db_config.R",
    "eICU": ROOT / "2_eicu_preprocessing" / "config" / "db_config.R",
}


def _password(dbname: str) -> str:
    if os.environ.get("PGPASSWORD"):
        return os.environ["PGPASSWORD"]
    text = _R_CONFIG[dbname].read_text(encoding="utf-8")
    m = re.search(r'password\s*=\s*"([^"]*)"', text)
    if not m:
        raise RuntimeError(f"No PGPASSWORD set and none found in {_R_CONFIG[dbname]}")
    return m.group(1)


def connect(dbname: str):
    return psycopg2.connect(
        host=os.environ.get("PGHOST", "localhost"),
        port=int(os.environ.get("PGPORT", "5432")),
        user=os.environ.get("PGUSER", "postgres"),
        password=_password(dbname),
        dbname=os.environ.get(f"{dbname.upper()}_DBNAME", dbname),
    )


def query(dbname: str, sql: str, params=None) -> pd.DataFrame:
    with connect(dbname) as con:
        return pd.read_sql_query(sql, con, params=params)
