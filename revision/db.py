# Database connections; credentials come from PG* environment variables
import os
import pandas as pd
import psycopg2


def connect(dbname: str):
    return psycopg2.connect(
        host=os.environ.get("PGHOST", "localhost"),
        port=int(os.environ.get("PGPORT", "5432")),
        user=os.environ.get("PGUSER", "postgres"),
        password=os.environ.get("PGPASSWORD"),
        options="-c default_transaction_read_only=on",
        dbname=os.environ.get(f"{dbname.upper()}_DBNAME", dbname),
    )


def query(dbname: str, sql: str, params=None) -> pd.DataFrame:
    with connect(dbname) as con:
        return pd.read_sql_query(sql, con, params=params)
