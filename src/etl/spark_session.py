"""SparkSession factory and partitioned Parquet I/O supporting Linux native and Windows local runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import uuid

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import StructType

from config.settings import Settings, get_settings


def resolve_layer_uri(layer: str, table_name: str, settings: Settings | None = None) -> str:
    """Resolve the filesystem path for a data lake layer (raw, bronze, silver, gold)."""
    cfg = settings or get_settings()
    base_dir = cfg.resolve_path(cfg.local_data_dir) / layer / table_name
    base_dir.parent.mkdir(parents=True, exist_ok=True)
    return str(base_dir)


def build_spark_session(settings: Settings | None = None, app_name: str | None = None) -> SparkSession:
    """Create or retrieve a configured SparkSession tuned for multi-million-row CSV/Parquet ETL."""
    cfg = settings or get_settings()
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    builder = (
        SparkSession.builder.appName(app_name or cfg.spark_app_name)
        .master(cfg.spark_master)
        .config("spark.driver.memory", cfg.spark_driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", cfg.spark_shuffle_partitions)
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.legacy.timeParserPolicy", "CORRECTED")
        .config("spark.ui.enabled", "false")
    )

    java_opts = (
        "--add-opens=java.base/java.lang=ALL-UNNAMED "
        "--add-opens=java.base/java.nio=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
        "--add-opens=java.base/sun.security.action=ALL-UNNAMED"
    )
    builder = builder.config("spark.driver.extraJavaOptions", java_opts)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _needs_windows_parquet_fallback() -> bool:
    """Return True on Windows when HADOOP_HOME (winutils.exe) is absent."""
    return os.name == "nt" and not os.environ.get("HADOOP_HOME")


def write_parquet_layer(df: DataFrame, uri: str) -> int:
    """Write a Spark DataFrame to partitioned Parquet in parallel; return row count."""
    if not _needs_windows_parquet_fallback():
        df.write.mode("overwrite").parquet(uri)
        return df.sparkSession.read.parquet(uri).count()

    out_dir = Path(uri)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_spark_schema.json").write_text(df.schema.json(), encoding="utf-8")

    target_dir_str = str(out_dir)

    def _write_arrow_partition(batches):
        writer = None
        part_rows = 0
        out_file = Path(target_dir_str) / f"part-{uuid.uuid4().hex}.parquet"
        try:
            for batch in batches:
                if batch.num_rows == 0:
                    continue
                if writer is None:
                    writer = pq.ParquetWriter(out_file, batch.schema, compression="snappy")
                writer.write_batch(batch)
                part_rows += batch.num_rows
        finally:
            if writer is not None:
                writer.close()
        yield pa.RecordBatch.from_pydict({"rows": pa.array([part_rows], type=pa.int64())})

    counts_df = df.mapInArrow(_write_arrow_partition, schema="rows long")
    total_rows = int(counts_df.agg({"rows": "sum"}).collect()[0][0] or 0)
    return total_rows


def read_parquet_layer(spark: SparkSession, uri: str) -> DataFrame:
    """Read partitioned Parquet into a Spark DataFrame (native on Linux, PyArrow on Windows)."""
    if not _needs_windows_parquet_fallback():
        return spark.read.parquet(uri)

    in_dir = Path(uri)
    parquet_files = sorted(in_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet part files found in {in_dir}")

    schema_file = in_dir / "_spark_schema.json"
    dataset = ds.dataset([str(p) for p in parquet_files], format="parquet")
    pdf = dataset.to_table().to_pandas()
    if schema_file.exists():
        schema = StructType.fromJson(json.loads(schema_file.read_text(encoding="utf-8")))
        return spark.createDataFrame(pdf, schema=schema)
    return spark.createDataFrame(pdf)
