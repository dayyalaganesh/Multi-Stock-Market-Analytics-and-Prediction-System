from datetime import datetime, timedelta

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator


PROJECT = "/home/ganesh/stock-market-prediction"
PYTHON = f"{PROJECT}/stock_env/bin/python"


def run_script(script):
    return (
        f"cd {PROJECT} && "
        f"{PYTHON} src/{script}.py"
    )


default_args = {
    "owner": "ganesh",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


with DAG(
    dag_id="stock_market_analytics_pipeline",
    description="End-to-end multi-stock analytics and ML prediction pipeline",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    max_active_tasks=3,
    tags=["stock-market", "analytics", "machine-learning"],
) as dag:

    validate_data = BashOperator(
        task_id="validate_stock_data",
        bash_command=run_script("data_validation"),
    )

    feature_engineering = BashOperator(
        task_id="feature_engineering",
        bash_command=run_script("feature_engineering"),
    )

    market_analysis = BashOperator(
        task_id="market_data_analysis",
        bash_command=run_script("market_data_analysis"),
    )

    trend_analysis = BashOperator(
        task_id="stock_trend_analysis",
        bash_command=run_script("stock_trend_analysis"),
    )

    returns_analysis = BashOperator(
        task_id="returns_volatility_analysis",
        bash_command=run_script("returns_volatility_analysis"),
    )

    moving_average_analysis = BashOperator(
        task_id="moving_average_analysis",
        bash_command=run_script("moving_average_analysis"),
    )

    ml_eda = BashOperator(
        task_id="ml_eda",
        bash_command=run_script("ml_eda"),
    )

    baseline_model = BashOperator(
        task_id="baseline_model",
        bash_command=run_script("baseline_model"),
    )

    model_comparison = BashOperator(
        task_id="model_comparison",
        bash_command=run_script("model_comparison"),
    )

    model_evaluation = BashOperator(
        task_id="model_evaluation",
        bash_command=run_script("model_evaluation"),
    )

    next_day_prediction = BashOperator(
        task_id="next_day_prediction",
        bash_command=run_script("best_model_prediction"),
    )

    # Main data-processing sequence
    validate_data >> feature_engineering

    # Independent stock analysis branches
    validate_data >> [
        market_analysis,
        trend_analysis,
        returns_analysis,
        moving_average_analysis,
    ]

    # Machine-learning branches
    feature_engineering >> [
        ml_eda,
        baseline_model,
        model_comparison,
    ]

    # Final prediction sequence
    model_comparison >> model_evaluation >> next_day_prediction
