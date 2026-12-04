from __future__ import annotations

import importlib
import sys
import types


def _install_airflow_stubs_if_missing():
    if "airflow" in sys.modules:
        return
    try:
        import airflow  # noqa: F401
        return
    except ImportError:
        pass

    airflow_mod = types.ModuleType("airflow")
    operators_mod = types.ModuleType("airflow.operators")
    python_mod = types.ModuleType("airflow.operators.python")

    class StubDAG:
        _active_dag = None

        def __init__(self, dag_id, **kwargs):
            self.dag_id = dag_id
            self.default_args = kwargs.get("default_args", {})
            self.schedule = kwargs.get("schedule")
            self.tasks = {}

        def __enter__(self):
            StubDAG._active_dag = self
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            StubDAG._active_dag = None

    class StubPythonOperator:
        def __init__(self, task_id, python_callable, **kwargs):
            self.task_id = task_id
            self.python_callable = python_callable
            self.downstream_task_ids = set()
            self.upstream_task_ids = set()
            if StubDAG._active_dag is not None:
                StubDAG._active_dag.tasks[task_id] = self

        def __rshift__(self, other):
            self.downstream_task_ids.add(other.task_id)
            other.upstream_task_ids.add(self.task_id)
            return other

    airflow_mod.DAG = StubDAG
    python_mod.PythonOperator = StubPythonOperator
    sys.modules["airflow"] = airflow_mod
    sys.modules["airflow.operators"] = operators_mod
    sys.modules["airflow.operators.python"] = python_mod


def test_lendingclub_etl_training_dag_structure():
    _install_airflow_stubs_if_missing()
    mod = importlib.import_module("dags.banking_etl_training_dag")
    dag = mod.dag

    assert dag.dag_id == "lendingclub_pyspark_etl_and_training"
    assert dag.default_args["retries"] == 2
    assert callable(dag.default_args["on_failure_callback"])

    expected = [
        "verify_raw_dataset",
        "bronze_ingestion",
        "silver_parallel_cleaning",
        "gold_feature_engineering",
        "data_quality_checks",
        "train_and_register_model",
    ]
    assert list(dag.tasks.keys()) == expected
    for i in range(len(expected) - 1):
        assert expected[i + 1] in dag.tasks[expected[i]].downstream_task_ids


def test_batch_loan_scoring_dag_structure():
    _install_airflow_stubs_if_missing()
    mod = importlib.import_module("dags.batch_loan_scoring_dag")
    dag = mod.dag

    assert dag.dag_id == "batch_loan_approval_scoring"
    assert "batch_score_recent_loans" in dag.tasks["verify_gold_available"].downstream_task_ids
