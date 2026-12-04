from __future__ import annotations

import pytest
from config.settings import Settings
from src.etl.spark_session import build_spark_session


@pytest.fixture(scope="session")
def spark_session():
    cfg = Settings(spark_master="local[2]")
    spark = build_spark_session(cfg, app_name="PyTest-LendingClub-ETL")
    yield spark
    spark.stop()
