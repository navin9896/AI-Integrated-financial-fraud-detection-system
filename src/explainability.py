import shap
import matplotlib
matplotlib.use('Agg') # non-interactive backend for thread-safety and files
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from src import config

logger = logging.getLogger(__name__)

class FraudExplainer:
    """Wraps SHAP to provide global and local explanation interfaces for XGBoost model predictions."""
    
    def __init__(self, model):
        self.model = model
        # Use TreeExplainer for tree-based XGBoost model
        self.explainer = shap.TreeExplainer(self.model)
        
    def generate_global_summary_plot(self, X: pd.DataFrame, save_path: Path = None) -> plt.Figure:
        """Create a SHAP Summary Plot showing global feature importance and distribution impacts.
        
        Args:
            X: Dataframe of features (e.g. test set)
            save_path: Path to save the PNG image
        """
        logger.info("Computing global SHAP values for summary plot...")
        # Subsample if too large to compute quickly
        if len(X) > 1000:
            X_sample = X.sample(1000, random_state=42)
        else:
            X_sample = X
            
        shap_values = self.explainer(X_sample)
        
        fig = plt.figure(figsize=(10, 6))
        # shap.summary_plot clears the figure or plots on active axes
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.title("SHAP Global Feature Importance Profile", fontsize=14, pad=15)
        plt.tight_layout()
        
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info("SHAP Summary Plot saved to %s", save_path)
            
        return fig
        
    def explain_instance_waterfall(self, X_instance: pd.DataFrame) -> plt.Figure:
        """Generate a SHAP waterfall plot explaining the prediction of a single transaction instance."""
        # Calculate shap values for this instance
        shap_values_inst = self.explainer(X_instance)
        
        fig = plt.figure(figsize=(10, 5))
        # Draw waterfall plot
        shap.plots.waterfall(shap_values_inst[0], show=False)
        plt.title("Local Explanation: Feature Contributions (Waterfall)", fontsize=12, pad=20)
        plt.tight_layout()
        
        return fig
        
    def get_local_contribution_table(self, X_instance: pd.DataFrame) -> pd.DataFrame:
        """Extract a structured dataframe showing feature names, original values, and SHAP contributions."""
        shap_values_inst = self.explainer(X_instance)
        
        contributions = shap_values_inst.values[0]
        base_value = shap_values_inst.base_values[0]
        feature_names = X_instance.columns.tolist()
        feature_values = X_instance.iloc[0].values
        
        df_contrib = pd.DataFrame({
            "Feature": feature_names,
            "Actual Value": feature_values,
            "SHAP Contribution (Log-Odds)": contributions
        })
        
        # Sort by absolute impact
        df_contrib["Absolute Impact"] = df_contrib["SHAP Contribution (Log-Odds)"].abs()
        df_contrib = df_contrib.sort_values(by="Absolute Impact", ascending=False).drop(columns=["Absolute Impact"])
        
        # Add metadata row for base value
        df_contrib.reset_index(drop=True, inplace=True)
        return df_contrib
        
    def get_force_plot_html(self, X_instance: pd.DataFrame) -> str:
        """Generate interactive SHAP force plot HTML string."""
        shap_values_inst = self.explainer(X_instance)
        
        # Get raw data and base value
        base_val = float(shap_values_inst.base_values[0])
        shap_vals = shap_values_inst.values[0]
        features = X_instance.iloc[0].values
        feat_names = X_instance.columns
        
        # Initialize Javascript in SHAP output
        shap.initjs()
        
        # Create force plot HTML object
        plot_obj = shap.force_plot(
            base_val, 
            shap_vals, 
            features, 
            feature_names=feat_names,
            matplotlib=False
        )
        
        # Wrap the plot into a standalone HTML package
        html_str = f"""
        <html>
            <head>
                <script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js"></script>
            </head>
            <body>
                {shap.plots._force.visualize(base_val, shap_vals, features, feature_names=feat_names)}
            </body>
        </html>
        """
        
        # Wait, the visualizer method outputs a JS rendering. Let's make sure it is handled nicely.
        # If the force_plot html fails to render or is too complex in iframe, we can display the bar contributions.
        # To make it extra safe, we return the html string representation.
        import json
        return shap.plots._force.render_HTML(plot_obj)
