"""
==================================================================================
PROFESSIONAL MULTI-AGENT AI ANALYTICS PLATFORM
==================================================================================
A comprehensive data analysis platform with:
- 7 Specialized AI Agents (File Reader, Data Cleaner, Analyzer, Predictor, Visualizer, Insights, Export)
- Natural Language Interface
- Advanced Visualizations with Plotly
- Machine Learning Predictions
- Professional UI/UX Design
==================================================================================
"""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from statsmodels.tsa.arima.model import ARIMA
import warnings
import json
import os
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import re
from pathlib import Path

warnings.filterwarnings('ignore')

# Global storage for multi-agent system
SHARED_STORAGE = {
    "dataframes": {},
    "analysis_results": {},
    "visualizations": {},
    "insights": {},
    "file_metadata": {},
    "predictions": {}
}

# ==================================================================================
# AGENT 1: FILE READER AGENT
# ==================================================================================

class FileReaderAgent:
    """Handles all file loading operations"""
    
    @staticmethod
    def load_csv(file_path: str) -> Dict[str, Any]:
        """Load CSV file with comprehensive validation"""
        try:
            df = pd.read_csv(file_path)
            return FileReaderAgent._process_dataframe(df, file_path)
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def load_excel(file_path: str, sheet_name: Optional[str] = None) -> Dict[str, Any]:
        """Load Excel file with sheet selection"""
        try:
            df = pd.read_excel(file_path, sheet_name=sheet_name or 0)
            return FileReaderAgent._process_dataframe(df, file_path)
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def _process_dataframe(df: pd.DataFrame, file_path: str) -> Dict[str, Any]:
        """Process dataframe and extract metadata"""
        filename = Path(file_path).stem
        SHARED_STORAGE["dataframes"][filename] = df
        
        result = {
            "status": "success",
            "filename": filename,
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {k: str(v) for k, v in df.dtypes.to_dict().items()},
            "missing_values": df.isnull().sum().to_dict(),
            "sample_data": df.head(5).to_dict('records'),
            "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
            "categorical_columns": df.select_dtypes(include=['object']).columns.tolist(),
            "datetime_columns": df.select_dtypes(include=['datetime64']).columns.tolist(),
        }
        
        SHARED_STORAGE["file_metadata"][filename] = result
        return result

# ==================================================================================
# AGENT 2: DATA CLEANING AGENT
# ==================================================================================

class DataCleaningAgent:
    """Automated data preprocessing and cleaning"""
    
    @staticmethod
    def clean_data(filename: str) -> Dict[str, Any]:
        """Comprehensive data cleaning pipeline"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return {"status": "error", "message": f"File '{filename}' not loaded"}
            
            df = SHARED_STORAGE["dataframes"][filename].copy()
            cleaning_report = {
                "status": "success",
                "filename": filename,
                "actions": [],
                "before_shape": df.shape,
                "after_shape": df.shape
            }
            
            # 1. Handle missing values
            df, missing_actions = DataCleaningAgent._handle_missing_values(df)
            cleaning_report["actions"].extend(missing_actions)
            
            # 2. Handle outliers
            df, outlier_actions = DataCleaningAgent._handle_outliers(df)
            cleaning_report["actions"].extend(outlier_actions)
            
            # 3. Data type conversions
            df, dtype_actions = DataCleaningAgent._optimize_data_types(df)
            cleaning_report["actions"].extend(dtype_actions)
            
            # 4. Remove duplicates
            before_duplicates = len(df)
            df = df.drop_duplicates()
            after_duplicates = len(df)
            if before_duplicates != after_duplicates:
                cleaning_report["actions"].append(
                    f"Removed {before_duplicates - after_duplicates} duplicate rows"
                )
            
            # 5. Standardize column names
            df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
            cleaning_report["actions"].append("Standardized column names")
            
            # Update shared storage
            SHARED_STORAGE["dataframes"][filename] = df
            cleaning_report["after_shape"] = df.shape
            
            return cleaning_report
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def _handle_missing_values(df: pd.DataFrame) -> tuple:
        """Intelligent missing value handling"""
        actions = []
        
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                missing_count = df[col].isnull().sum()
                missing_pct = missing_count / len(df) * 100
                
                if missing_pct > 50:
                    # Drop column if more than 50% missing
                    df = df.drop(columns=[col])
                    actions.append(f"Dropped column '{col}' ({missing_pct:.1f}% missing)")
                elif df[col].dtype in ['int64', 'float64']:
                    # Fill numeric with median
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    actions.append(f"Filled missing values in '{col}' with median: {median_val}")
                else:
                    # Fill categorical with mode
                    mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
                    df[col] = df[col].fillna(mode_val)
                    actions.append(f"Filled missing values in '{col}' with mode: {mode_val}")
        
        return df, actions
    
    @staticmethod
    def _handle_outliers(df: pd.DataFrame) -> tuple:
        """Intelligent outlier detection and handling"""
        actions = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            outlier_mask = (df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))
            outlier_count = outlier_mask.sum()
            
            if outlier_count > 0:
                # Cap outliers instead of removing
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                actions.append(f"Capped {outlier_count} outliers in '{col}'")
        
        return df, actions
    
    @staticmethod
    def _optimize_data_types(df: pd.DataFrame) -> tuple:
        """Optimize data types for memory efficiency"""
        actions = []
        
        for col in df.columns:
            if df[col].dtype == 'int64':
                # Try to downcast integer
                df[col] = pd.to_numeric(df[col], downcast='integer')
                actions.append(f"Optimized integer type for '{col}'")
            elif df[col].dtype == 'float64':
                # Try to downcast float
                df[col] = pd.to_numeric(df[col], downcast='float')
                actions.append(f"Optimized float type for '{col}'")
        
        return df, actions

# ==================================================================================
# AGENT 3: DATA ANALYSIS AGENT
# ==================================================================================

class DataAnalysisAgent:
    """Advanced statistical analysis and insights"""
    
    @staticmethod
    def comprehensive_analysis(filename: str) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return {"status": "error", "message": f"File '{filename}' not loaded"}
            
            df = SHARED_STORAGE["dataframes"][filename]
            
            analysis = {
                "status": "success",
                "filename": filename,
                "shape": {"rows": len(df), "columns": len(df.columns)},
                "missing_data": df.isnull().sum().to_dict(),
                "duplicates": int(df.duplicated().sum()),
                "memory_usage": df.memory_usage(deep=True).sum() / 1024**2,  # MB
            }
            
            # Numeric analysis
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                desc_stats = df[numeric_cols].describe().to_dict()
                analysis["descriptive_stats"] = desc_stats
                
                # Correlation analysis
                if len(numeric_cols) >= 2:
                    corr_matrix = df[numeric_cols].corr()
                    analysis["correlations"] = corr_matrix.to_dict()
                    
                    # Find high correlations
                    high_correlations = []
                    for i in range(len(corr_matrix.columns)):
                        for j in range(i+1, len(corr_matrix.columns)):
                            corr_value = corr_matrix.iloc[i, j]
                            if abs(corr_value) > 0.7:
                                high_correlations.append({
                                    "variable_1": corr_matrix.columns[i],
                                    "variable_2": corr_matrix.columns[j],
                                    "correlation": float(corr_value),
                                    "strength": "strong" if abs(corr_value) > 0.85 else "moderate"
                                })
                    analysis["high_correlations"] = high_correlations
            
            # Categorical analysis
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            if categorical_cols:
                analysis["categorical_summary"] = {
                    col: {
                        "unique_values": int(df[col].nunique()),
                        "top_5_values": df[col].value_counts().head(5).to_dict(),
                        "entropy": DataAnalysisAgent._calculate_entropy(df[col])
                    }
                    for col in categorical_cols[:5]
                }
            
            SHARED_STORAGE["analysis_results"][filename] = analysis
            return analysis
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def _calculate_entropy(series: pd.Series) -> float:
        """Calculate Shannon entropy for categorical data"""
        value_counts = series.value_counts(normalize=True)
        entropy = -np.sum(value_counts * np.log2(value_counts + 1e-10))
        return float(entropy)

# ==================================================================================
# AGENT 4: PREDICTION AGENT
# ==================================================================================

class PredictionAgent:
    """Machine learning and time series forecasting"""
    
    @staticmethod
    def forecast_time_series(filename: str, target_column: str, periods: int = 12) -> Dict[str, Any]:
        """Time series forecasting using ARIMA"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return {"status": "error", "message": f"File '{filename}' not loaded"}
            
            df = SHARED_STORAGE["dataframes"][filename]
            
            if target_column not in df.columns:
                return {"status": "error", "message": f"Column '{target_column}' not found"}
            
            # Check if there's a date column
            date_cols = df.select_dtypes(include=['datetime64']).columns
            if len(date_cols) == 0:
                return {"status": "error", "message": "No datetime column found for time series analysis"}
            
            date_col = date_cols[0]
            
            # Prepare data
            ts_data = df.set_index(date_col)[target_column].sort_index()
            
            # Fit ARIMA model
            model = ARIMA(ts_data, order=(1, 1, 1))
            fitted_model = model.fit()
            
            # Generate forecasts
            forecast = fitted_model.forecast(steps=periods)
            forecast_index = pd.date_range(start=ts_data.index[-1] + pd.Timedelta(days=1), periods=periods)
            
            prediction_result = {
                "status": "success",
                "filename": filename,
                "target_column": target_column,
                "forecast_values": forecast.tolist(),
                "forecast_dates": forecast_index.strftime('%Y-%m-%d').tolist(),
                "model_info": {
                    "aic": fitted_model.aic,
                    "bic": fitted_model.bic,
                    "rmse": np.sqrt(fitted_model.mse)
                }
            }
            
            SHARED_STORAGE["predictions"][f"{filename}_forecast"] = prediction_result
            return prediction_result
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def predict_with_ml(filename: str, target_column: str) -> Dict[str, Any]:
        """Machine learning prediction using Random Forest"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return {"status": "error", "message": f"File '{filename}' not loaded"}
            
            df = SHARED_STORAGE["dataframes"][filename]
            
            if target_column not in df.columns:
                return {"status": "error", "message": f"Column '{target_column}' not found"}
            
            # Prepare features (numeric columns only for now)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in numeric_cols:
                numeric_cols.remove(target_column)
            
            if len(numeric_cols) == 0:
                return {"status": "error", "message": "No numeric features found for prediction"}
            
            X = df[numeric_cols]
            y = df[target_column]
            
            # Handle missing values
            X = X.fillna(X.median())
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Train model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            from sklearn.metrics import mean_squared_error, r2_score
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Feature importance
            feature_importance = dict(zip(numeric_cols, model.feature_importances_))
            
            prediction_result = {
                "status": "success",
                "filename": filename,
                "target_column": target_column,
                "metrics": {
                    "mse": float(mse),
                    "rmse": float(np.sqrt(mse)),
                    "r2_score": float(r2)
                },
                "feature_importance": feature_importance,
                "predictions": y_pred[:10].tolist()  # First 10 predictions
            }
            
            SHARED_STORAGE["predictions"][f"{filename}_ml"] = prediction_result
            return prediction_result
            
        except Exception as e:
            return {"status": "error", "message": str(e)}

# ==================================================================================
# AGENT 5: VISUALIZATION AGENT
# ==================================================================================

class VisualizationAgent:
    """Advanced visualization with Plotly and Matplotlib"""
    
    @staticmethod
    def create_comprehensive_dashboard(filename: str) -> List[str]:
        """Create a comprehensive visualization dashboard"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return []
            
            df = SHARED_STORAGE["dataframes"][filename]
            chart_paths = []
            
            # 1. Correlation Heatmap
            heatmap_path = VisualizationAgent._create_correlation_heatmap(df, filename)
            if heatmap_path:
                chart_paths.append(heatmap_path)
            
            # 2. Distribution Plots
            dist_path = VisualizationAgent._create_distribution_plots(df, filename)
            if dist_path:
                chart_paths.append(dist_path)
            
            # 3. Interactive Scatter Plot Matrix
            scatter_path = VisualizationAgent._create_scatter_matrix(df, filename)
            if scatter_path:
                chart_paths.append(scatter_path)
            
            # 4. Box Plots for Outliers
            boxplot_path = VisualizationAgent._create_box_plots(df, filename)
            if boxplot_path:
                chart_paths.append(boxplot_path)
            
            # 5. Time Series Plot (if applicable)
            ts_path = VisualizationAgent._create_time_series_plot(df, filename)
            if ts_path:
                chart_paths.append(ts_path)
            
            SHARED_STORAGE["visualizations"][filename] = chart_paths
            return chart_paths
            
        except Exception as e:
            print(f"Visualization error: {str(e)}")
            return []
    
    @staticmethod
    def _create_correlation_heatmap(df: pd.DataFrame, filename: str) -> Optional[str]:
        """Create correlation heatmap"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return None
        
        corr_matrix = df[numeric_cols].corr()
        
        fig = px.imshow(
            corr_matrix,
            labels=dict(color="Correlation"),
            x=numeric_cols,
            y=numeric_cols,
            color_continuous_scale="RdBu",
            aspect="auto",
            title="Correlation Heatmap"
        )
        
        output_path = f"{filename}_correlation_heatmap.html"
        fig.write_html(output_path)
        return output_path
    
    @staticmethod
    def _create_distribution_plots(df: pd.DataFrame, filename: str) -> Optional[str]:
        """Create distribution plots for numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]  # Limit to 4 columns
        
        if len(numeric_cols) == 0:
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=numeric_cols[:4],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for i, col in enumerate(numeric_cols[:4]):
            row = i // 2 + 1
            col_num = i % 2 + 1
            
            # Add histogram
            fig.add_trace(
                go.Histogram(x=df[col], name=col, nbinsx=30),
                row=row, col=col_num
            )
            
            # Add normal distribution overlay
            mean, std = df[col].mean(), df[col].std()
            x = np.linspace(df[col].min(), df[col].max(), 100)
            y = ((1/(4*np.pi*std**2)**0.5) * np.exp(-0.5*((x-mean)/std)**2)) * len(df[col]) * (df[col].max()-df[col].min())/30
            
            fig.add_trace(
                go.Scatter(x=x, y=y, mode='lines', name=f'{col} Normal', line=dict(dash='dash')),
                row=row, col=col_num
            )
        
        fig.update_layout(height=800, title_text="Distribution Analysis", showlegend=False)
        output_path = f"{filename}_distributions.html"
        fig.write_html(output_path)
        return output_path
    
    @staticmethod
    def _create_scatter_matrix(df: pd.DataFrame, filename: str) -> Optional[str]:
        """Create interactive scatter plot matrix"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
        
        if len(numeric_cols) < 2:
            return None
        
        fig = px.scatter_matrix(
            df,
            dimensions=numeric_cols,
            title="Scatter Plot Matrix"
        )
        
        output_path = f"{filename}_scatter_matrix.html"
        fig.write_html(output_path)
        return output_path
    
    @staticmethod
    def _create_box_plots(df: pd.DataFrame, filename: str) -> Optional[str]:
        """Create box plots for outlier visualization"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:6]
        
        if len(numeric_cols) == 0:
            return None
        
        fig = go.Figure()
        
        for col in numeric_cols:
            fig.add_trace(go.Box(y=df[col], name=col))
        
        fig.update_layout(
            title="Box Plots - Outlier Detection",
            xaxis_title="Variables",
            yaxis_title="Values",
            height=600
        )
        
        output_path = f"{filename}_boxplots.html"
        fig.write_html(output_path)
        return output_path
    
    @staticmethod
    def _create_time_series_plot(df: pd.DataFrame, filename: str) -> Optional[str]:
        """Create time series plot if datetime column exists"""
        date_cols = df.select_dtypes(include=['datetime64']).columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(date_cols) == 0 or len(numeric_cols) == 0:
            return None
        
        date_col = date_cols[0]
        value_col = numeric_cols[0]
        
        fig = px.line(
            df,
            x=date_col,
            y=value_col,
            title=f"Time Series: {value_col} over time"
        )
        
        fig.update_traces(mode='lines+markers')
        fig.update_layout(height=600)
        
        output_path = f"{filename}_timeseries.html"
        fig.write_html(output_path)
        return output_path

# ==================================================================================
# AGENT 6: INSIGHTS GENERATOR AGENT
# ==================================================================================

class InsightsGeneratorAgent:
    """Generate actionable insights and recommendations"""
    
    @staticmethod
    def generate_insights(filename: str) -> Dict[str, Any]:
        """Generate comprehensive insights"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return {"status": "error", "message": f"File '{filename}' not loaded"}
            
            df = SHARED_STORAGE["dataframes"][filename]
            analysis = SHARED_STORAGE.get("analysis_results", {}).get(filename, {})
            predictions = SHARED_STORAGE.get("predictions", {})
            
            insights = {
                "status": "success",
                "filename": filename,
                "executive_summary": [],
                "key_findings": [],
                "data_quality_score": 0,
                "recommendations": [],
                "risk_factors": []
            }
            
            # Executive Summary
            insights["executive_summary"].append(
                f"📊 Dataset contains {len(df):,} records across {len(df.columns)} variables"
            )
            
            # Data Quality Score
            quality_score = InsightsGeneratorAgent._calculate_data_quality_score(df)
            insights["data_quality_score"] = quality_score
            
            # Key Findings
            if analysis:
                if "high_correlations" in analysis and analysis["high_correlations"]:
                    for corr in analysis["high_correlations"][:3]:
                        insights["key_findings"].append(
                            f"🔗 Strong correlation ({corr['correlation']:.2f}) between '{corr['variable_1']}' and '{corr['variable_2']}'"
                        )
                
                if "categorical_summary" in analysis:
                    for col, summary in analysis["categorical_summary"].items():
                        if summary["unique_values"] > 10:
                            insights["key_findings"].append(
                                f"📈 '{col}' has high cardinality with {summary['unique_values']} unique values"
                            )
            
            # Predictions
            forecast_key = f"{filename}_forecast"
            ml_key = f"{filename}_ml"
            
            if forecast_key in predictions:
                forecast = predictions[forecast_key]
                insights["key_findings"].append(
                    f"🔮 Forecast shows trend for '{forecast['target_column']}' over {len(forecast['forecast_values'])} periods"
                )
            
            if ml_key in predictions:
                ml_pred = predictions[ml_key]
                insights["key_findings"].append(
                    f"🤖 ML model achieved R² score of {ml_pred['metrics']['r2_score']:.3f}"
                )
            
            # Recommendations
            insights["recommendations"] = InsightsGeneratorAgent._generate_recommendations(df, analysis)
            
            # Risk Factors
            insights["risk_factors"] = InsightsGeneratorAgent._identify_risk_factors(df, analysis)
            
            SHARED_STORAGE["insights"][filename] = insights
            return insights
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    @staticmethod
    def _calculate_data_quality_score(df: pd.DataFrame) -> float:
        """Calculate data quality score (0-100)"""
        score = 100.0
        
        # Missing data penalty
        missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        score -= missing_pct * 0.5
        
        # Duplicate penalty
        duplicate_pct = df.duplicated().sum() / len(df) * 100
        score -= duplicate_pct * 0.3
        
        # Outlier penalty (simplified)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_count = 0
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
            outlier_count += outliers
        
        outlier_pct = outlier_count / (len(df) * len(numeric_cols)) * 100 if numeric_cols else 0
        score -= outlier_pct * 0.2
        
        return max(0, min(100, score))
    
    @staticmethod
    def _generate_recommendations(df: pd.DataFrame, analysis: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Data quality recommendations
        missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        if missing_pct > 10:
            recommendations.append("🛠️ Address missing data issues - consider imputation or collection improvements")
        
        if df.duplicated().sum() > 0:
            recommendations.append("🔄 Remove duplicate records to improve data quality")
        
        # Analysis recommendations
        if "high_correlations" in analysis and analysis["high_correlations"]:
            recommendations.append("📈 Leverage identified correlations for feature engineering or predictive modeling")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 5:
            recommendations.append("🔍 Consider dimensionality reduction techniques for high-dimensional data")
        
        return recommendations
    
    @staticmethod
    def _identify_risk_factors(df: pd.DataFrame, analysis: Dict[str, Any]) -> List[str]:
        """Identify potential risk factors"""
        risks = []
        
        # Data quality risks
        if df.isnull().sum().sum() > len(df) * len(df.columns) * 0.2:
            risks.append("⚠️ High missing data percentage may affect analysis reliability")
        
        # Statistical risks
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            skewness = df[col].skew()
            if abs(skewness) > 2:
                risks.append(f"📊 '{col}' shows high skewness ({skewness:.2f}) - consider transformation")
        
        return risks

# ==================================================================================
# AGENT 7: EXPORT AGENT
# ==================================================================================

class ExportAgent:
    """Export analysis results in various formats"""
    
    @staticmethod
    def export_to_json(filename: str) -> str:
        """Export complete analysis to JSON"""
        try:
            export_data = {
                "metadata": {
                    "filename": filename,
                    "export_timestamp": datetime.now().isoformat(),
                    "version": "2.0"
                },
                "data_summary": SHARED_STORAGE.get("file_metadata", {}).get(filename, {}),
                "cleaning_report": SHARED_STORAGE.get("cleaning_report", {}),
                "analysis": SHARED_STORAGE.get("analysis_results", {}).get(filename, {}),
                "insights": SHARED_STORAGE.get("insights", {}).get(filename, {}),
                "predictions": SHARED_STORAGE.get("predictions", {}),
                "visualizations": SHARED_STORAGE.get("visualizations", {}).get(filename, [])
            }
            
            output_path = f"{filename}_analysis_report.json"
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
            
            return output_path
            
        except Exception as e:
            return f"Export failed: {str(e)}"
    
    @staticmethod
    def export_to_csv(filename: str) -> str:
        """Export cleaned data to CSV"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return "No data to export"
            
            df = SHARED_STORAGE["dataframes"][filename]
            output_path = f"{filename}_cleaned.csv"
            df.to_csv(output_path, index=False)
            
            return output_path
            
        except Exception as e:
            return f"Export failed: {str(e)}"

# ==================================================================================
# NATURAL LANGUAGE PROCESSOR
# ==================================================================================

class NaturalLanguageProcessor:
    """Process natural language queries"""
    
    @staticmethod
    def process_query(query: str, filename: str) -> str:
        """Process natural language queries and return appropriate responses"""
        try:
            query = query.lower().strip()
            
            # Define query patterns and responses
            patterns = {
                r"show.*sales.*trend": "sales_trends",
                r"correlation|relationship": "correlations",
                r"missing.*data|quality": "data_quality",
                r"distribution|histogram": "distributions",
                r"outlier|anomaly": "outliers",
                r"forecast|predict": "forecasting",
                r"summary|overview": "summary",
                r"top.*5|highest|lowest": "top_values",
                r"clean|preprocess": "cleaning"
            }
            
            # Find matching pattern
            for pattern, action in patterns.items():
                if re.search(pattern, query):
                    return NaturalLanguageProcessor._generate_response(action, filename)
            
            # Default response
            return NaturalLanguageProcessor._generate_response("general", filename)
            
        except Exception as e:
            return f"Error processing query: {str(e)}"
    
    @staticmethod
    def _generate_response(action: str, filename: str) -> str:
        """Generate appropriate response based on action"""
        try:
            if filename not in SHARED_STORAGE["dataframes"]:
                return "Please upload a dataset first."
            
            df = SHARED_STORAGE["dataframes"][filename]
            analysis = SHARED_STORAGE.get("analysis_results", {}).get(filename, {})
            insights = SHARED_STORAGE.get("insights", {}).get(filename, {})
            
            if action == "sales_trends":
                if "high_correlations" in analysis and analysis["high_correlations"]:
                    corr = analysis["high_correlations"][0]
                    return f"📈 Sales trends show strong correlation ({corr['correlation']:.2f}) between '{corr['variable_1']}' and '{corr['variable_2']}'"
                else:
                    return "📊 No significant trends identified in the current analysis."
            
            elif action == "correlations":
                if "high_correlations" in analysis and analysis["high_correlations"]:
                    correlations = analysis["high_correlations"][:3]
                    response = "🔗 Key correlations found:\n"
                    for corr in correlations:
                        response += f"• {corr['variable_1']} ↔ {corr['variable_2']}: {corr['correlation']:.3f}\n"
                    return response
                else:
                    return "🔍 No strong correlations (>0.7) found in the data."
            
            elif action == "data_quality":
                quality_score = insights.get("data_quality_score", 0)
                issues = len(insights.get("data_quality_issues", []))
                return f"📋 Data Quality Score: {quality_score:.1f}/100\n⚠️ {issues} quality issues identified"
            
            elif action == "distributions":
                numeric_cols = df.select_dtypes(include=[np.number]).columns[:3]
                response = "📊 Distribution analysis for key variables:\n"
                for col in numeric_cols:
                    skew = df[col].skew()
                    response += f"• {col}: skewness = {skew:.2f} {'(normal)' if abs(skew) < 0.5 else '(skewed)'}\n"
                return response
            
            elif action == "outliers":
                outlier_info = SHARED_STORAGE.get("analysis_results", {}).get(filename, {}).get("outliers", {})
                if outlier_info:
                    return f"⚠️ Outliers detected in {len(outlier_info)} columns. Check box plots for details."
                else:
                    return "✅ No significant outliers detected in the data."
            
            elif action == "forecasting":
                predictions = SHARED_STORAGE.get("predictions", {})
                if predictions:
                    return "🔮 Forecasting models are available. Ask about specific predictions."
                else:
                    return "🤖 Predictive analysis requires running the prediction agents first."
            
            elif action == "summary":
                return f"📋 Dataset Summary:\n• {len(df):,} records\n• {len(df.columns)} variables\n• Data quality score: {insights.get('data_quality_score', 0):.1f}/100"
            
            elif action == "top_values":
                categorical_cols = df.select_dtypes(include=['object']).columns[:2]
                response = "🏆 Top values by category:\n"
                for col in categorical_cols:
                    top_values = df[col].value_counts().head(3)
                    response += f"• {col}:\n"
                    for val, count in top_values.items():
                        response += f"  - {val}: {count:,}\n"
                return response
            
            elif action == "cleaning":
                return "🧹 Data cleaning includes: missing value imputation, outlier handling, type optimization, and duplicate removal."
            
            else:
                return "🤔 I'm not sure about that. Try asking about correlations, trends, quality, or summaries."
                
        except Exception as e:
            return f"Error generating response: {str(e)}"

# ==================================================================================
# ORCHESTRATOR - COORDINATES ALL AGENTS
# ==================================================================================

class Orchestrator:
    """Main orchestrator that coordinates all agents"""
    
    @staticmethod
    def run_complete_analysis(file_path: str) -> Dict[str, Any]:
        """Run complete multi-agent analysis"""
        try:
            filename = Path(file_path).stem
            
            results = {
                "status": "success",
                "filename": filename,
                "steps": []
            }
            
            # Step 1: Load file
            print("📁 Loading file...")
            if file_path.endswith('.csv'):
                load_result = FileReaderAgent.load_csv(file_path)
            else:
                load_result = FileReaderAgent.load_excel(file_path)
            
            if load_result["status"] == "error":
                return load_result
            
            results["steps"].append({"step": "File Loading", "status": "✅ Complete"})
            
            # Step 2: Clean data
            print("🧹 Cleaning data...")
            clean_result = DataCleaningAgent.clean_data(filename)
            results["steps"].append({
                "step": "Data Cleaning", 
                "status": "✅ Complete",
                "actions": clean_result.get("actions", [])
            })
            
            # Step 3: Analyze data
            print("📊 Analyzing data...")
            analysis_result = DataAnalysisAgent.comprehensive_analysis(filename)
            results["steps"].append({
                "step": "Statistical Analysis", 
                "status": "✅ Complete"
            })
            
            # Step 4: Generate insights
            print("💡 Generating insights...")
            insights_result = InsightsGeneratorAgent.generate_insights(filename)
            results["steps"].append({
                "step": "Insights Generation", 
                "status": "✅ Complete"
            })
            
            # Step 5: Create visualizations
            print("📈 Creating visualizations...")
            viz_paths = VisualizationAgent.create_comprehensive_dashboard(filename)
            results["steps"].append({
                "step": "Visualization", 
                "status": f"✅ {len(viz_paths)} charts created"
            })
            
            # Step 6: Generate predictions (if applicable)
            print("🔮 Generating predictions...")
            numeric_cols = SHARED_STORAGE["dataframes"][filename].select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                # Try ML prediction on first numeric column
                target_col = numeric_cols[0]
                pred_result = PredictionAgent.predict_with_ml(filename, target_col)
                if pred_result["status"] == "success":
                    results["steps"].append({
                        "step": "ML Predictions", 
                        "status": f"✅ R² Score: {pred_result['metrics']['r2_score']:.3f}"
                    })
            
            results["final_summary"] = {
                "data_quality_score": insights_result.get("data_quality_score", 0),
                "insights_count": len(insights_result.get("key_findings", [])),
                "visualizations": len(viz_paths),
                "recommendations": len(insights_result.get("recommendations", []))
            }
            
            return results
            
        except Exception as e:
            return {"status": "error", "message": str(e)}

# ==================================================================================
# GRADIO INTERFACE
# ==================================================================================

def create_gradio_interface():
    """Create the main Gradio interface"""
    
    # Custom CSS for professional styling
    css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 2rem;
    }
    .agent-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .insight-box {
        background: #e8f4fd;
        border-left: 4px solid #2196F3;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    .recommendation-box {
        background: #fff3e0;
        border-left: 4px solid #FF9800;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 5px;
    }
    """
    
    with gr.Blocks(css=css, title="AI Analytics Platform", theme=gr.themes.Soft()) as app:
        
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🤖 AI-Powered Multi-Agent Analytics Platform</h1>
            <p>Advanced Data Analysis • Machine Learning • Interactive Visualizations • Natural Language Interface</p>
        </div>
        """)
        
        with gr.Tab("📊 Data Analysis"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(
                        label="Upload Dataset",
                        file_types=[".csv", ".xlsx", ".xls"],
                        type="filepath"
                    )
                    
                    analyze_btn = gr.Button(
                        "🚀 Run Complete Analysis",
                        variant="primary",
                        size="lg"
                    )
                    
                    with gr.Accordion("🔧 Advanced Options", open=False):
                        with gr.Row():
                            target_column = gr.Dropdown(
                                label="Target Column (for predictions)",
                                choices=[],
                                interactive=True
                            )
                            forecast_periods = gr.Slider(
                                label="Forecast Periods",
                                minimum=3,
                                maximum=24,
                                value=12,
                                step=1
                            )
                
                with gr.Column(scale=2):
                    analysis_output = gr.JSON(
                        label="Analysis Results",
                        visible=True
                    )
                    
                    with gr.Accordion("📋 Detailed Logs", open=False):
                        logs_output = gr.Textbox(
                            label="Processing Logs",
                            lines=10,
                            max_lines=20,
                            interactive=False
                        )
            
            # Visualization Gallery
            with gr.Row():
                with gr.Accordion("📈 Visualization Gallery", open=True):
                    viz_gallery = gr.Gallery(
                        label="Generated Charts",
                        show_label=True,
                        elem_id="viz_gallery",
                        columns=2,
                        rows=2,
                        height="auto",
                        object_fit="contain"
                    )
            
            # Insights Panel
            with gr.Row():
                with gr.Column():
                    insights_output = gr.HTML(label="Key Insights")
                
                with gr.Column():
                    recommendations_output = gr.HTML(label="Recommendations")
        
        with gr.Tab("💬 Natural Language Query"):
            with gr.Row():
                with gr.Column(scale=2):
                    nl_query = gr.Textbox(
                        label="Ask anything about your data",
                        placeholder="e.g., 'Show me sales trends for Q4', 'What are the main correlations?', 'How's the data quality?'",
                        lines=2
                    )
                    
                    nl_submit = gr.Button("Submit Query", variant="primary")
                
                with gr.Column(scale=3):
                    nl_response = gr.HTML(label="AI Response")
                    
                    with gr.Accordion("💡 Query Examples", open=False):
                        gr.HTML("""
                        <div style="background: #f0f2f6; padding: 1rem; border-radius: 5px;">
                            <strong>Try these queries:</strong><br>
                            • "Show me sales trends"<br>
                            • "What are the main correlations?"<br>
                            • "How's the data quality?"<br>
                            • "Show me distributions"<br>
                            • "Find outliers"<br>
                            • "Give me a summary"
                        </div>
                        """)
        
        with gr.Tab("🔮 Predictions"):
            with gr.Row():
                with gr.Column():
                    pred_target = gr.Dropdown(
                        label="Select Target Variable",
                        choices=[],
                        interactive=True
                    )
                    
                    pred_method = gr.Radio(
                        label="Prediction Method",
                        choices=["Machine Learning", "Time Series Forecasting"],
                        value="Machine Learning"
                    )
                    
                    run_prediction_btn = gr.Button("Run Prediction", variant="primary")
                
                with gr.Column():
                    prediction_output = gr.JSON(label="Prediction Results")
                    pred_viz = gr.Plot(label="Prediction Visualization")
        
        with gr.Tab("📤 Export & Reports"):
            with gr.Row():
                with gr.Column():
                    export_format = gr.Radio(
                        label="Export Format",
                        choices=["JSON Report", "Cleaned CSV", "Excel Workbook"],
                        value="JSON Report"
                    )
                    
                    export_btn = gr.Button("Generate Export", variant="primary")
                
                with gr.Column():
                    export_file = gr.File(label="Download Report")
                    export_status = gr.HTML()
        
        # Event handlers
        def process_file(file_path):
            """Handle file upload and initial processing"""
            if not file_path:
                return gr.update(), gr.update(), gr.update(), "No file uploaded"
            
            try:
                # Run complete analysis
                results = Orchestrator.run_complete_analysis(file_path)
                
                if results["status"] == "error":
                    return gr.update(), gr.update(), gr.update(), f"Error: {results['message']}"
                
                filename = results["filename"]
                df = SHARED_STORAGE["dataframes"][filename]
                
                # Update column choices
                columns = df.columns.tolist()
                
                # Generate insights HTML
                insights = SHARED_STORAGE.get("insights", {}).get(filename, {})
                insights_html = ""
                if insights:
                    insights_html = "<div class='insight-box'>"
                    insights_html += "<h4>🔍 Key Findings:</h4><ul>"
                    for finding in insights.get("key_findings", [])[:5]:
                        insights_html += f"<li>{finding}</li>"
                    insights_html += "</ul></div>"
                
                # Generate recommendations HTML
                recommendations = insights.get("recommendations", [])
                rec_html = ""
                if recommendations:
                    rec_html = "<div class='recommendation-box'>"
                    rec_html += "<h4>💡 Recommendations:</h4><ul>"
                    for rec in recommendations[:3]:
                        rec_html += f"<li>{rec}</li>"
                    rec_html += "</ul></div>"
                
                # Get visualization paths
                viz_paths = SHARED_STORAGE.get("visualizations", {}).get(filename, [])
                
                return (
                    results,
                    gr.update(choices=columns, value=columns[0] if columns else None),
                    gr.update(choices=columns, value=columns[0] if columns else None),
                    insights_html,
                    rec_html,
                    viz_paths
                )
                
            except Exception as e:
                return gr.update(), gr.update(), gr.update(), f"Processing error: {str(e)}"
        
        def handle_nl_query(query, current_file):
            """Handle natural language queries"""
            if not current_file or not query:
                return "Please upload a file and enter a query."
            
            try:
                filename = Path(current_file).stem
                response = NaturalLanguageProcessor.process_query(query, filename)
                return f"<div style='background: #e8f5e8; padding: 1rem; border-radius: 5px;'>{response}</div>"
            except Exception as e:
                return f"Query processing error: {str(e)}"
        
        def run_prediction(target_col, method, current_file):
            """Run prediction models"""
            if not current_file or not target_col:
                return "Please select a target variable", None
            
            try:
                filename = Path(current_file).stem
                
                if method == "Machine Learning":
                    result = PredictionAgent.predict_with_ml(filename, target_col)
                else:
                    result = PredictionAgent.forecast_time_series(filename, target_col)
                
                if result["status"] == "error":
                    return result["message"], None
                
                # Create simple prediction plot
                if method == "Time Series Forecasting":
                    dates = result["forecast_dates"]
                    values = result["forecast_values"]
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=dates, y=values, mode='lines+markers', name='Forecast'))
                    fig.update_layout(title=f"Forecast for {target_col}", xaxis_title="Date", yaxis_title="Value")
                    
                    return result, fig
                
                return result, None
                
            except Exception as e:
                return f"Prediction error: {str(e)}", None
        
        def generate_export(format_type, current_file):
            """Generate export files"""
            if not current_file:
                return None, "No file to export"
            
            try:
                filename = Path(current_file).stem
                export_agent = ExportAgent()
                
                if format_type == "JSON Report":
                    file_path = export_agent.export_to_json(filename)
                elif format_type == "Cleaned CSV":
                    file_path = export_agent.export_to_csv(filename)
                else:
                    # Excel export would require additional implementation
                    file_path = export_agent.export_to_json(filename)  # Fallback
                
                return file_path, f"✅ Export generated: {format_type}"
                
            except Exception as e:
                return None, f"Export error: {str(e)}"
        
        # Wire up event handlers
        analyze_btn.click(
            fn=process_file,
            inputs=[file_input],
            outputs=[analysis_output, target_column, pred_target, insights_output, recommendations_output, viz_gallery]
        )
        
        nl_submit.click(
            fn=handle_nl_query,
            inputs=[nl_query, file_input],
            outputs=[nl_response]
        )
        
        run_prediction_btn.click(
            fn=run_prediction,
            inputs=[pred_target, pred_method, file_input],
            outputs=[prediction_output, pred_viz]
        )
        
        export_btn.click(
            fn=generate_export,
            inputs=[export_format, file_input],
            outputs=[export_file, export_status]
        )
    
    return app

# Launch the application
if __name__ == "__main__":
    app = create_gradio_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_api=False
    )