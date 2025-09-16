"""
MLflow configuration and setup for TradingAgents.

This module provides MLflow experiment tracking and tracing capabilities
for the TradingAgents system, enabling observability of GenAI agents
throughout the trading decision process.
"""

import os
import mlflow
import mlflow.tracing
from typing import Dict, Any, Optional
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLflowConfig:
    """Configuration class for MLflow experiment tracking and tracing."""
    
    def __init__(
        self,
        experiment_name: str = "TradingAgents",
        tracking_uri: Optional[str] = None,
        enable_tracing: bool = True,
        enable_autolog: bool = True
    ):
        """
        Initialize MLflow configuration.
        
        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking URI (defaults to local file system)
            enable_tracing: Whether to enable MLflow tracing
            enable_autolog: Whether to enable automatic logging
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or "file:./mlruns"
        self.enable_tracing = enable_tracing
        self.enable_autolog = enable_autolog
        
        # Initialize MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Set up MLflow tracking and tracing."""
        try:
            # Set tracking URI
            mlflow.set_tracking_uri(self.tracking_uri)
            
            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(
                    self.experiment_name,
                    tags={
                        "description": "TradingAgents GenAI Experiment",
                        "created_at": datetime.now().isoformat(),
                        "framework": "LangGraph + MLflow"
                    }
                )
                logger.info(f"Created new experiment: {self.experiment_name} (ID: {experiment_id})")
            else:
                experiment_id = experiment.experiment_id
                logger.info(f"Using existing experiment: {self.experiment_name} (ID: {experiment_id})")
            
            # Set the experiment
            mlflow.set_experiment(experiment_name=self.experiment_name)
            
            # Enable tracing if requested
            if self.enable_tracing:
                self._setup_tracing()
            
            # Enable autolog if requested
            if self.enable_autolog:
                self._setup_autolog()
                
        except Exception as e:
            logger.error(f"Failed to setup MLflow: {e}")
            raise
    
    def _setup_tracing(self):
        """Set up MLflow tracing for GenAI libraries."""
        try:
            # Enable tracing for various GenAI libraries
            # Note: These will be imported and configured when needed
            logger.info("MLflow tracing enabled for GenAI libraries")
            
            # Note: MLflow 3.3.2 uses different tracing configuration
            # The tracing setup is handled automatically when libraries are imported
            # and autolog is enabled
            
        except Exception as e:
            logger.error(f"Failed to setup MLflow tracing: {e}")
            raise
    
    def _setup_autolog(self):
        """Set up automatic logging for various libraries."""
        try:
            # Enable autolog for scikit-learn if available
            try:
                import sklearn
                mlflow.sklearn.autolog()
                logger.info("Enabled MLflow autolog for scikit-learn")
            except ImportError:
                logger.info("scikit-learn not available, skipping sklearn autolog")
            except AttributeError:
                logger.info("sklearn autolog not available in this MLflow version")
            
            # Note: MLflow 3.3.2 has different autolog APIs
            # pandas autolog is not available in this version
            logger.info("MLflow autolog setup completed")
            
        except Exception as e:
            logger.error(f"Failed to setup MLflow autolog: {e}")
            raise
    
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None):
        """
        Start a new MLflow run.
        
        Args:
            run_name: Name for this run
            tags: Additional tags for this run
            
        Returns:
            MLflow run object
        """
        try:
            # Create default tags
            default_tags = {
                "framework": "TradingAgents",
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0"
            }
            
            if tags:
                default_tags.update(tags)
            
            # Start the run
            run = mlflow.start_run(run_name=run_name, tags=default_tags)
            logger.info(f"Started MLflow run: {run.info.run_id}")
            return run
            
        except Exception as e:
            logger.error(f"Failed to start MLflow run: {e}")
            raise
    
    def log_trading_parameters(self, config: Dict[str, Any]):
        """
        Log trading configuration parameters.
        
        Args:
            config: Trading configuration dictionary
        """
        try:
            # Log configuration parameters
            for key, value in config.items():
                if isinstance(value, (str, int, float, bool)):
                    mlflow.log_param(key, value)
                else:
                    mlflow.log_param(key, str(value))
            
            logger.info(f"Logged {len(config)} trading parameters")
            
        except Exception as e:
            logger.error(f"Failed to log trading parameters: {e}")
            raise
    
    def log_trading_metrics(self, metrics: Dict[str, float]):
        """
        Log trading performance metrics.
        
        Args:
            metrics: Dictionary of metrics to log
        """
        try:
            for key, value in metrics.items():
                mlflow.log_metric(key, value)
            
            logger.info(f"Logged {len(metrics)} trading metrics")
            
        except Exception as e:
            logger.error(f"Failed to log trading metrics: {e}")
            raise
    
    def log_trading_artifacts(self, artifacts: Dict[str, str]):
        """
        Log trading artifacts (files, reports, etc.).
        
        Args:
            artifacts: Dictionary mapping artifact names to file paths
        """
        try:
            for name, file_path in artifacts.items():
                if os.path.exists(file_path):
                    mlflow.log_artifact(file_path, name)
                else:
                    logger.warning(f"Artifact file not found: {file_path}")
            
            logger.info(f"Logged {len(artifacts)} trading artifacts")
            
        except Exception as e:
            logger.error(f"Failed to log trading artifacts: {e}")
            raise


def setup_genai_tracing():
    """
    Set up tracing for GenAI libraries used in TradingAgents.
    
    This function enables automatic tracing for LangChain, LangGraph,
    and other GenAI libraries used in the trading agents.
    """
    try:
        # Enable tracing for LangChain
        try:
            import langchain
            mlflow.langchain.autolog()
            logger.info("Enabled MLflow tracing for LangChain")
        except ImportError:
            logger.info("LangChain not available, skipping LangChain tracing")
        except AttributeError:
            logger.info("LangChain autolog not available in this MLflow version")
        
        # Enable tracing for LangGraph
        try:
            import langgraph
            mlflow.langgraph.autolog()
            logger.info("Enabled MLflow tracing for LangGraph")
        except ImportError:
            logger.info("LangGraph not available, skipping LangGraph tracing")
        except AttributeError:
            logger.info("LangGraph autolog not available in this MLflow version")
        
        # Enable tracing for OpenAI
        try:
            import openai
            mlflow.openai.autolog()
            logger.info("Enabled MLflow tracing for OpenAI")
        except ImportError:
            logger.info("OpenAI not available, skipping OpenAI tracing")
        except AttributeError:
            logger.info("OpenAI autolog not available in this MLflow version")
        
        # Enable tracing for Anthropic
        try:
            import anthropic
            mlflow.anthropic.autolog()
            logger.info("Enabled MLflow tracing for Anthropic")
        except ImportError:
            logger.info("Anthropic not available, skipping Anthropic tracing")
        except AttributeError:
            logger.info("Anthropic autolog not available in this MLflow version")
        
        # Enable tracing for Google GenAI
        try:
            import google.generativeai
            mlflow.google.autolog()
            logger.info("Enabled MLflow tracing for Google GenAI")
        except ImportError:
            logger.info("Google GenAI not available, skipping Google GenAI tracing")
        except AttributeError:
            logger.info("Google GenAI autolog not available in this MLflow version")
        
    except Exception as e:
        logger.error(f"Failed to setup GenAI tracing: {e}")
        raise


def create_trading_run(
    symbol: str,
    date: str,
    config: Dict[str, Any],
    run_name: Optional[str] = None
) -> mlflow.ActiveRun:
    """
    Create a new MLflow run for a trading analysis.
    
    Args:
        symbol: Stock symbol being analyzed
        date: Date of analysis
        config: Trading configuration
        run_name: Optional custom run name
        
    Returns:
        Active MLflow run
    """
    # Create run name if not provided
    if run_name is None:
        run_name = f"trading_analysis_{symbol}_{date}"
    
    # Create tags
    tags = {
        "symbol": symbol,
        "analysis_date": date,
        "run_type": "trading_analysis"
    }
    
    # Start run and log parameters
    mlflow_config = MLflowConfig()
    run = mlflow_config.start_run(run_name=run_name, tags=tags)
    mlflow_config.log_trading_parameters(config)
    
    return run
