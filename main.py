from tradingagents.graph.mlflow_trading_graph import MLflowTradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.mlflow_config import MLflowConfig
import mlflow

# Create a custom config
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "google"  # Use a different model
config["backend_url"] = "https://generativelanguage.googleapis.com/v1"  # Use a different backend
config["deep_think_llm"] = "gemini-2.0-flash"  # Use a different model
config["quick_think_llm"] = "gemini-2.0-flash"  # Use a different model
config["max_debate_rounds"] = 1  # Increase debate rounds
config["online_tools"] = True  # Increase debate rounds

# Initialize MLflow configuration
mlflow_config = MLflowConfig(
    experiment_name="TradingAgents_Experiments",
    enable_tracing=True,
    enable_autolog=True
)

# Initialize with MLflow integration
ta = MLflowTradingAgentsGraph(
    debug=True, 
    config=config,
    mlflow_config=mlflow_config,
    enable_tracing=True
)

# Run trading analysis with MLflow experiment tracking
print("Starting trading analysis with MLflow tracking...")
print(f"MLflow UI available at: {mlflow.get_tracking_uri()}")
print(f"Experiment: {mlflow_config.experiment_name}")

# Run the analysis with MLflow tracking
_, decision = ta.propagate_with_mlflow(
    company_name="NVDA", 
    trade_date="2024-05-10",
    run_name="NVDA_analysis_2024-05-10",
    tags={
        "analysis_type": "full_analysis",
        "priority": "high",
        "test_run": "true"
    }
)

print(f"Trading decision: {decision}")
print(f"Run ID: {ta.get_current_run_id()}")
print(f"Logged metrics: {ta.get_run_metrics()}")
print(f"Logged artifacts: {ta.get_run_artifacts()}")

# Memorize mistakes and reflect
# ta.reflect_and_remember(1000) # parameter is the position returns
