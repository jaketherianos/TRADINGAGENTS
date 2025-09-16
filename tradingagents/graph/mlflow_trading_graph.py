"""
MLflow-enhanced TradingAgentsGraph with experiment tracking and tracing.

This module extends the base TradingAgentsGraph with MLflow integration
for comprehensive experiment tracking and GenAI agent tracing.
"""

import os
import mlflow
import mlflow.tracing
from typing import Dict, Any, Tuple, Optional
from datetime import datetime
import logging

from .trading_graph import TradingAgentsGraph
from ..mlflow_config import MLflowConfig, setup_genai_tracing, create_trading_run

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLflowTradingAgentsGraph(TradingAgentsGraph):
    """
    MLflow-enhanced version of TradingAgentsGraph.
    
    This class extends the base TradingAgentsGraph with MLflow experiment
    tracking and tracing capabilities for comprehensive observability.
    """
    
    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
        mlflow_config: Optional[MLflowConfig] = None,
        enable_tracing: bool = True
    ):
        """
        Initialize the MLflow-enhanced trading agents graph.
        
        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary
            mlflow_config: MLflow configuration object
            enable_tracing: Whether to enable MLflow tracing
        """
        # Initialize base class
        super().__init__(selected_analysts, debug, config)
        
        # MLflow configuration
        self.mlflow_config = mlflow_config or MLflowConfig(
            experiment_name="TradingAgents",
            enable_tracing=enable_tracing
        )
        self.enable_tracing = enable_tracing
        
        # Set up GenAI tracing
        if enable_tracing:
            setup_genai_tracing()
            logger.info("MLflow tracing enabled for GenAI libraries")
        
        # Current run tracking
        self.current_run = None
        self.run_metrics = {}
        self.run_artifacts = {}
    
    def propagate_with_mlflow(
        self, 
        company_name: str, 
        trade_date: str,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None
    ) -> Tuple[Dict[str, Any], Any]:
        """
        Run the trading agents graph with MLflow experiment tracking.
        
        Args:
            company_name: Company symbol to analyze
            trade_date: Date for the analysis
            run_name: Optional custom run name
            tags: Additional tags for the run
            
        Returns:
            Tuple of (final_state, processed_signal)
        """
        # Create MLflow run
        run_tags = {
            "symbol": company_name,
            "analysis_date": trade_date,
            "analysts": ",".join(self.selected_analysts),
            "llm_provider": self.config.get("llm_provider", "unknown"),
            "debug_mode": str(self.debug)
        }
        
        if tags:
            run_tags.update(tags)
        
        if run_name is None:
            run_name = f"trading_analysis_{company_name}_{trade_date}_{datetime.now().strftime('%H%M%S')}"
        
        # Start MLflow run
        self.current_run = self.mlflow_config.start_run(
            run_name=run_name,
            tags=run_tags
        )
        
        try:
            # Log configuration parameters
            self.mlflow_config.log_trading_parameters(self.config)
            
            # Log analysis metadata
            mlflow.log_param("company_name", company_name)
            mlflow.log_param("trade_date", trade_date)
            mlflow.log_param("selected_analysts", ",".join(self.selected_analysts))
            mlflow.log_param("max_debate_rounds", self.config.get("max_debate_rounds", 1))
            mlflow.log_param("online_tools", self.config.get("online_tools", False))
            
            # Run the trading analysis with tracing
            if self.enable_tracing:
                final_state, decision = self._propagate_with_tracing(company_name, trade_date)
            else:
                final_state, decision = self.propagate(company_name, trade_date)
            
            # Log results and metrics
            self._log_trading_results(final_state, decision)
            
            # Log artifacts if available
            self._log_trading_artifacts(company_name, trade_date)
            
            logger.info(f"Successfully completed trading analysis for {company_name} on {trade_date}")
            
            return final_state, decision
            
        except Exception as e:
            # Log error
            mlflow.log_param("error", str(e))
            mlflow.log_metric("success", 0)
            logger.error(f"Trading analysis failed for {company_name}: {e}")
            raise
            
        finally:
            # End the run
            if self.current_run:
                mlflow.end_run()
                self.current_run = None
    
    def _propagate_with_tracing(self, company_name: str, trade_date: str) -> Tuple[Dict[str, Any], Any]:
        """
        Run the trading analysis with MLflow tracing enabled.
        
        Args:
            company_name: Company symbol to analyze
            trade_date: Date for the analysis
            
        Returns:
            Tuple of (final_state, processed_signal)
        """
        self.ticker = company_name
        
        # Initialize state
        init_agent_state = self.propagator.create_initial_state(company_name, trade_date)
        args = self.propagator.get_graph_args()
        
        # Use MLflow tracing decorator for the main graph execution
        @mlflow.trace
        def execute_trading_graph():
            if self.debug:
                # Debug mode with tracing
                trace = []
                for chunk in self.graph.stream(init_agent_state, **args):
                    if len(chunk["messages"]) == 0:
                        pass
                    else:
                        chunk["messages"][-1].pretty_print()
                        trace.append(chunk)
                return trace[-1]
            else:
                # Standard mode
                return self.graph.invoke(init_agent_state, **args)
        
        # Execute with tracing
        final_state = execute_trading_graph()
        
        # Store current state for reflection
        self.curr_state = final_state
        
        # Log state
        self._log_state(trade_date, final_state)
        
        # Return decision and processed signal
        return final_state, self.process_signal(final_state["final_trade_decision"])
    
    def _log_trading_results(self, final_state: Dict[str, Any], decision: Any):
        """
        Log trading analysis results to MLflow.
        
        Args:
            final_state: Final state from the trading analysis
            decision: Processed trading decision
        """
        try:
            # Log key metrics
            metrics = {
                "analysis_completed": 1,
                "success": 1,
                "timestamp": datetime.now().timestamp()
            }
            
            # Log decision confidence if available
            if hasattr(decision, 'confidence'):
                metrics["decision_confidence"] = decision.confidence
            
            # Log state metrics
            if "market_report" in final_state:
                metrics["has_market_report"] = 1
            if "sentiment_report" in final_state:
                metrics["has_sentiment_report"] = 1
            if "news_report" in final_state:
                metrics["has_news_report"] = 1
            if "fundamentals_report" in final_state:
                metrics["has_fundamentals_report"] = 1
            
            # Log debate rounds if available
            if "debate_rounds" in final_state:
                metrics["debate_rounds"] = final_state["debate_rounds"]
            
            self.mlflow_config.log_trading_metrics(metrics)
            
            # Log decision as parameter
            mlflow.log_param("final_decision", str(decision))
            
            # Log state summary
            state_summary = {
                "company_of_interest": final_state.get("company_of_interest", ""),
                "trade_date": final_state.get("trade_date", ""),
                "has_market_report": "market_report" in final_state,
                "has_sentiment_report": "sentiment_report" in final_state,
                "has_news_report": "news_report" in final_state,
                "has_fundamentals_report": "fundamentals_report" in final_state
            }
            
            for key, value in state_summary.items():
                mlflow.log_param(f"state_{key}", str(value))
            
            logger.info("Logged trading results to MLflow")
            
        except Exception as e:
            logger.error(f"Failed to log trading results: {e}")
    
    def _log_trading_artifacts(self, company_name: str, trade_date: str):
        """
        Log trading artifacts to MLflow.
        
        Args:
            company_name: Company symbol
            trade_date: Analysis date
        """
        try:
            artifacts = {}
            
            # Check for result files
            results_dir = os.path.join(self.config.get("project_dir", "."), "results", company_name, trade_date)
            if os.path.exists(results_dir):
                # Log all report files
                reports_dir = os.path.join(results_dir, "reports")
                if os.path.exists(reports_dir):
                    for file in os.listdir(reports_dir):
                        if file.endswith('.md'):
                            file_path = os.path.join(reports_dir, file)
                            artifacts[f"report_{file}"] = file_path
                
                # Log message tool log if exists
                log_file = os.path.join(results_dir, "message_tool.log")
                if os.path.exists(log_file):
                    artifacts["message_tool_log"] = log_file
            
            # Log artifacts
            if artifacts:
                self.mlflow_config.log_trading_artifacts(artifacts)
                logger.info(f"Logged {len(artifacts)} artifacts to MLflow")
            
        except Exception as e:
            logger.error(f"Failed to log trading artifacts: {e}")
    
    def log_custom_metric(self, name: str, value: float, step: Optional[int] = None):
        """
        Log a custom metric to the current MLflow run.
        
        Args:
            name: Metric name
            value: Metric value
            step: Optional step number
        """
        try:
            if step is not None:
                mlflow.log_metric(name, value, step=step)
            else:
                mlflow.log_metric(name, value)
            
            # Store in run metrics for reference
            self.run_metrics[name] = value
            
        except Exception as e:
            logger.error(f"Failed to log custom metric {name}: {e}")
    
    def log_custom_artifact(self, name: str, file_path: str):
        """
        Log a custom artifact to the current MLflow run.
        
        Args:
            name: Artifact name
            file_path: Path to the artifact file
        """
        try:
            if os.path.exists(file_path):
                mlflow.log_artifact(file_path, name)
                self.run_artifacts[name] = file_path
                logger.info(f"Logged artifact {name}: {file_path}")
            else:
                logger.warning(f"Artifact file not found: {file_path}")
                
        except Exception as e:
            logger.error(f"Failed to log custom artifact {name}: {e}")
    
    def get_current_run_id(self) -> Optional[str]:
        """Get the current MLflow run ID."""
        if self.current_run:
            return self.current_run.info.run_id
        return None
    
    def get_run_metrics(self) -> Dict[str, float]:
        """Get metrics logged in the current run."""
        return self.run_metrics.copy()
    
    def get_run_artifacts(self) -> Dict[str, str]:
        """Get artifacts logged in the current run."""
        return self.run_artifacts.copy()
