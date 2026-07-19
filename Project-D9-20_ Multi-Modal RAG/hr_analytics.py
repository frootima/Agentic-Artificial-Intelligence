"""
hr_analytics.py — TechCorp India HR Analytics Module
Core functions for attrition analysis and prediction.
Part of the Multimodal RAG demo knowledge base.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict


def load_hr_data(csv_path: str) -> pd.DataFrame:
    """Load and validate the HR analytics CSV dataset.
    
    Args:
        csv_path: Path to kaggle_hr_analytics.csv
    Returns:
        Cleaned DataFrame with 1470 employee records
    """
    df = pd.read_csv(csv_path, encoding="utf-8")
    required_cols = ["Age","Attrition","Department","MonthlyIncome",
                     "OverTime","JobSatisfaction","YearsAtCompany"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def calculate_attrition_rate(df: pd.DataFrame,
                              by_column: Optional[str] = None) -> Dict:
    """Calculate attrition rate overall or by a grouping column.
    
    Args:
        df: HR DataFrame with Attrition column
        by_column: Optional column to group by (e.g., "Department")
    Returns:
        Dictionary with attrition rates as percentages
    """
    if by_column:
        groups = df.groupby(by_column)["Attrition"].apply(
            lambda x: x.str.upper().eq("YES").mean() * 100
        ).round(2)
        return groups.to_dict()
    overall = df["Attrition"].str.upper().eq("YES").mean() * 100
    return {"overall": round(overall, 2)}


def identify_at_risk_employees(df: pd.DataFrame,
                                threshold: float = 0.7) -> pd.DataFrame:
    """Flag employees with high attrition risk using a simple rule engine.
    
    Risk factors:
        - OverTime = Yes (+0.3)
        - JobSatisfaction <= 2 (+0.25)
        - YearsAtCompany <= 2 (+0.2)
        - Age < 28 (+0.15)
        - MonthlyIncome < 50000 (+0.1)
    """
    risk = pd.Series(0.0, index=df.index)
    if "OverTime" in df.columns:
        risk += (df["OverTime"].str.upper() == "YES") * 0.30
    if "JobSatisfaction" in df.columns:
        risk += (df["JobSatisfaction"] <= 2) * 0.25
    if "YearsAtCompany" in df.columns:
        risk += (df["YearsAtCompany"] <= 2) * 0.20
    if "Age" in df.columns:
        risk += (df["Age"] < 28) * 0.15
    if "MonthlyIncome" in df.columns:
        risk += (df["MonthlyIncome"] < 50000) * 0.10
    df = df.copy()
    df["attrition_risk_score"] = risk.clip(0, 1)
    df["attrition_risk_label"] = pd.cut(
        df["attrition_risk_score"],
        bins=[0, 0.4, 0.7, 1.0],
        labels=["LOW", "MEDIUM", "HIGH"]
    )
    return df[df["attrition_risk_score"] >= threshold]


class HRAnalyticsDashboard:
    """Main analytics dashboard for TechCorp HR team."""
    
    def __init__(self, data_path: str):
        self.df = load_hr_data(data_path)
        self.attrition_rates = calculate_attrition_rate(self.df, "Department")
    
    def get_summary(self) -> Dict:
        """Return key HR metrics for dashboard display."""
        return {
            "total_employees":     len(self.df),
            "overall_attrition":   calculate_attrition_rate(self.df)["overall"],
            "dept_attrition":      self.attrition_rates,
            "avg_monthly_income":  round(self.df["MonthlyIncome"].mean(), 0),
            "overtime_pct":        round(
                (self.df["OverTime"].str.upper() == "YES").mean() * 100, 1),
            "high_risk_count":     len(identify_at_risk_employees(self.df)),
        }
    
    def top_attrition_departments(self, n: int = 3) -> List[str]:
        """Return the top N departments by attrition rate."""
        return sorted(self.attrition_rates, 
                      key=self.attrition_rates.get, 
                      reverse=True)[:n]


if __name__ == "__main__":
    dashboard = HRAnalyticsDashboard("kaggle_hr_analytics.csv")
    summary = dashboard.get_summary()
    print(f"TechCorp HR Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"Top attrition departments: {dashboard.top_attrition_departments()}")
