"""
Example script demonstrating MLflow integration with TradingAgents.

This script shows how to use the MLflow-enhanced TradingAgentsGraph
for experiment tracking and GenAI agent tracing.
"""

import os
import sys
import mlflow
from datetime import datetime

# Add the parent directory to the path so we can import tradingagents
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradingagents.graph.mlflow_trading_graph import MLflowTradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.mlflow_config import MLflowConfig


def run_trading_analysis_example():
    """Run a complete trading analysis example with MLflow tracking."""
    
    print("🚀 Starting TradingAgents MLflow Integration Example")
    print("=" * 60)
    
    # Create custom configuration
    config = DEFAULT_CONFIG.copy()
    config.update({
        "llm_provider": "google",
        "backend_url": "https://generativelanguage.googleapis.com/v1",
        "deep_think_llm": "gemini-2.0-flash",
        "quick_think_llm": "gemini-2.0-flash",
        "max_debate_rounds": 1,
        "online_tools": True
    })
    
    # Initialize MLflow configuration
    mlflow_config = MLflowConfig(
        experiment_name="TradingAgents_Demo",
        enable_tracing=True,
        enable_autolog=True
    )
    
    print(f"📊 MLflow Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"🧪 Experiment: {mlflow_config.experiment_name}")
    print()
    
    # Initialize the MLflow-enhanced trading graph
    ta = MLflowTradingAgentsGraph(
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=True,
        config=config,
        mlflow_config=mlflow_config,
        enable_tracing=True
    )
    
    # Define analysis parameters
    symbol = "NVDA"
    analysis_date = "2024-05-10"
    
    print(f"📈 Analyzing {symbol} for date {analysis_date}")
    print("🔍 Running with analysts: market, social, news, fundamentals")
    print()
    
    try:
        # Run the trading analysis with MLflow tracking
        final_state, decision = ta.propagate_with_mlflow(
            company_name=symbol,
            trade_date=analysis_date,
            run_name=f"{symbol}_analysis_{analysis_date}_{datetime.now().strftime('%H%M%S')}",
            tags={
                "analysis_type": "demo_analysis",
                "symbol": symbol,
                "date": analysis_date,
                "demo_run": "true"
            }
        )
        
        print("✅ Analysis completed successfully!")
        print(f"📋 Final Decision: {decision}")
        print(f"🆔 Run ID: {ta.get_current_run_id()}")
        print()
        
        # Display logged metrics
        metrics = ta.get_run_metrics()
        if metrics:
            print("📊 Logged Metrics:")
            for name, value in metrics.items():
                print(f"   {name}: {value}")
            print()
        
        # Display logged artifacts
        artifacts = ta.get_run_artifacts()
        if artifacts:
            print("📁 Logged Artifacts:")
            for name, path in artifacts.items():
                print(f"   {name}: {path}")
            print()
        
        # Log some custom metrics
        ta.log_custom_metric("analysis_duration_seconds", 45.2)
        ta.log_custom_metric("confidence_score", 0.85)
        
        print("🎯 Custom metrics logged successfully!")
        print()
        
        # Show how to access MLflow UI
        print("🌐 To view results in MLflow UI:")
        print(f"   Run: mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")
        print("   Then open: http://localhost:5000")
        print()
        
        return final_state, decision
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        raise


def run_multiple_analyses():
    """Run multiple trading analyses to demonstrate experiment tracking."""
    
    print("🔄 Running Multiple Trading Analyses")
    print("=" * 40)
    
    # Configuration
    config = DEFAULT_CONFIG.copy()
    config.update({
        "llm_provider": "google",
        "backend_url": "https://generativelanguage.googleapis.com/v1",
        "deep_think_llm": "gemini-2.0-flash",
        "quick_think_llm": "gemini-2.0-flash",
        "max_debate_rounds": 1,
        "online_tools": True
    })
    
    mlflow_config = MLflowConfig(
        experiment_name="TradingAgents_Multi_Analysis",
        enable_tracing=True
    )
    
    ta = MLflowTradingAgentsGraph(
        selected_analysts=["market", "news"],  # Fewer analysts for faster execution
        debug=False,  # Disable debug for cleaner output
        config=config,
        mlflow_config=mlflow_config,
        enable_tracing=True
    )
    
    # Analyze multiple symbols
    symbols = ["NVDA", "AAPL", "MSFT"]
    date = "2024-05-10"
    
    results = {}
    
    for symbol in symbols:
        print(f"📊 Analyzing {symbol}...")
        
        try:
            final_state, decision = ta.propagate_with_mlflow(
                company_name=symbol,
                trade_date=date,
                run_name=f"{symbol}_multi_analysis_{date}",
                tags={
                    "batch_analysis": "true",
                    "symbol": symbol,
                    "date": date
                }
            )
            
            results[symbol] = decision
            print(f"   ✅ {symbol}: {decision}")
            
        except Exception as e:
            print(f"   ❌ {symbol}: Failed - {e}")
            results[symbol] = None
    
    print(f"\n📋 Batch Analysis Results:")
    for symbol, decision in results.items():
        status = "✅" if decision else "❌"
        print(f"   {status} {symbol}: {decision}")
    
    return results


if __name__ == "__main__":
    print("🤖 TradingAgents MLflow Integration Demo")
    print("=" * 50)
    print()
    
    # Run single analysis example
    print("1️⃣ Single Analysis Example")
    print("-" * 30)
    run_trading_analysis_example()
    
    print("\n" + "=" * 50)
    print()
    
    # Ask user if they want to run multiple analyses
    try:
        response = input("Run multiple analyses example? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            print("\n2️⃣ Multiple Analyses Example")
            print("-" * 30)
            run_multiple_analyses()
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user")
    
    print("\n🎉 Demo completed!")
    print("Check the MLflow UI to explore your experiments and traces!")
