# MLflow Integration for TradingAgents

This document describes the MLflow integration for the TradingAgents project, providing comprehensive experiment tracking and GenAI agent tracing capabilities.

## Overview

The MLflow integration adds the following capabilities to TradingAgents:

- **Experiment Tracking**: Track trading analysis runs with parameters, metrics, and artifacts
- **GenAI Tracing**: Trace LangChain, LangGraph, and other GenAI library calls
- **Artifact Logging**: Automatically log trading reports and analysis results
- **Custom Metrics**: Log custom trading performance metrics
- **Production Monitoring**: Monitor trading agents in production environments

## Features

### 🧪 Experiment Tracking
- Automatic experiment creation and management
- Parameter logging for trading configurations
- Metric tracking for analysis performance
- Artifact storage for reports and logs

### 🔍 GenAI Tracing
- Automatic tracing for LangChain and LangGraph
- Support for OpenAI, Anthropic, Google GenAI, and other providers
- Detailed trace visibility in MLflow UI
- Performance monitoring for LLM calls

### 📊 Custom Metrics
- Trading decision confidence scores
- Analysis completion metrics
- Performance timing data
- Custom business metrics

### 📁 Artifact Management
- Automatic logging of trading reports
- Message tool logs
- Analysis state snapshots
- Custom artifact support

## Quick Start

### 1. Install Dependencies

```bash
pip install mlflow mlflow-tracing
```

### 2. Basic Usage

```python
from tradingagents.graph.mlflow_trading_graph import MLflowTradingAgentsGraph
from tradingagents.mlflow_config import MLflowConfig

# Initialize MLflow configuration
mlflow_config = MLflowConfig(
    experiment_name="TradingAgents_Experiments",
    enable_tracing=True
)

# Create MLflow-enhanced trading graph
ta = MLflowTradingAgentsGraph(
    debug=True,
    config=config,
    mlflow_config=mlflow_config,
    enable_tracing=True
)

# Run analysis with MLflow tracking
final_state, decision = ta.propagate_with_mlflow(
    company_name="NVDA",
    trade_date="2024-05-10",
    run_name="NVDA_analysis_2024-05-10"
)
```

### 3. View Results

Start the MLflow UI:
```bash
mlflow ui
```

Open http://localhost:5000 to view your experiments and traces.

## Configuration

### MLflowConfig Parameters

```python
mlflow_config = MLflowConfig(
    experiment_name="TradingAgents",           # Experiment name
    tracking_uri="file:./mlruns",             # Tracking URI (optional)
    enable_tracing=True,                      # Enable GenAI tracing
    enable_autolog=True                       # Enable automatic logging
)
```

### Tracking URIs

- **Local File System**: `file:./mlruns` (default)
- **SQLite**: `sqlite:///mlflow.db`
- **PostgreSQL**: `postgresql://user:pass@localhost/mlflow`
- **MLflow Server**: `http://localhost:5000`

## Advanced Usage

### Custom Metrics

```python
# Log custom metrics
ta.log_custom_metric("confidence_score", 0.85)
ta.log_custom_metric("analysis_duration", 45.2, step=1)
```

### Custom Artifacts

```python
# Log custom artifacts
ta.log_custom_artifact("custom_report", "/path/to/report.pdf")
```

### Batch Analysis

```python
# Run multiple analyses
symbols = ["NVDA", "AAPL", "MSFT"]
for symbol in symbols:
    ta.propagate_with_mlflow(
        company_name=symbol,
        trade_date="2024-05-10",
        run_name=f"{symbol}_analysis"
    )
```

## Tracing Configuration

### Supported Libraries

The integration automatically traces:
- **LangChain**: All LangChain operations
- **LangGraph**: Graph execution traces
- **OpenAI**: API calls and responses
- **Anthropic**: Claude API calls
- **Google GenAI**: Gemini API calls

### Tracing Settings

```python
import mlflow.tracing

# Configure tracing
mlflow.tracing.set_tracing_config(
    sampling_ratio=1.0,           # Log all traces
    max_traces_per_request=1000,   # Max traces per request
    enable_async_logging=True      # Better performance
)
```

## Production Deployment

### Lightweight Tracing

For production, use the lightweight tracing package:

```bash
pip install mlflow-tracing
```

This reduces the installation size by 95% while maintaining full tracing capabilities.

### Async Logging

Enable async logging for better performance:

```python
mlflow.tracing.set_tracing_config(enable_async_logging=True)
```

### Environment Variables

```bash
export MLFLOW_TRACKING_URI="http://your-mlflow-server:5000"
export MLFLOW_EXPERIMENT_NAME="TradingAgents_Production"
```

## Examples

### Complete Example

See `examples/mlflow_example.py` for a complete working example.

### Running Examples

```bash
# Run the basic example
python examples/mlflow_example.py

# Run with custom experiment
MLFLOW_EXPERIMENT_NAME="My_Trading_Experiment" python examples/mlflow_example.py
```

## Monitoring and Debugging

### View Traces

1. Start MLflow UI: `mlflow ui`
2. Navigate to your experiment
3. Click on a run to view details
4. Go to the "Traces" tab to see GenAI traces

### Debug Mode

Enable debug mode for detailed output:

```python
ta = MLflowTradingAgentsGraph(debug=True, ...)
```

### Logging

The integration uses Python logging. Set log level:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## Best Practices

### 1. Experiment Organization
- Use descriptive experiment names
- Tag runs with meaningful metadata
- Group related analyses

### 2. Parameter Logging
- Log all configuration parameters
- Use consistent parameter names
- Include version information

### 3. Metric Tracking
- Track both technical and business metrics
- Use consistent metric names
- Include timestamps

### 4. Artifact Management
- Log all important outputs
- Use descriptive artifact names
- Clean up old artifacts regularly

### 5. Performance
- Use async logging in production
- Consider sampling for high-volume scenarios
- Monitor storage usage

## Troubleshooting

### Common Issues

1. **Tracing not working**: Ensure GenAI libraries are imported before enabling tracing
2. **Artifacts not found**: Check file paths and permissions
3. **Performance issues**: Enable async logging and consider sampling
4. **Storage full**: Clean up old experiments and artifacts

### Debug Steps

1. Check MLflow logs: `mlflow.logs`
2. Verify tracking URI: `mlflow.get_tracking_uri()`
3. Test basic logging: `mlflow.log_param("test", "value")`
4. Check file permissions for artifact storage

## API Reference

### MLflowTradingAgentsGraph

Main class extending TradingAgentsGraph with MLflow capabilities.

#### Methods

- `propagate_with_mlflow()`: Run analysis with MLflow tracking
- `log_custom_metric()`: Log custom metrics
- `log_custom_artifact()`: Log custom artifacts
- `get_current_run_id()`: Get current run ID
- `get_run_metrics()`: Get logged metrics
- `get_run_artifacts()`: Get logged artifacts

### MLflowConfig

Configuration class for MLflow setup.

#### Methods

- `start_run()`: Start new MLflow run
- `log_trading_parameters()`: Log configuration parameters
- `log_trading_metrics()`: Log performance metrics
- `log_trading_artifacts()`: Log analysis artifacts

## Contributing

When adding new MLflow features:

1. Follow the existing patterns
2. Add comprehensive logging
3. Include error handling
4. Update documentation
5. Add tests

## License

This MLflow integration follows the same license as the main TradingAgents project.
