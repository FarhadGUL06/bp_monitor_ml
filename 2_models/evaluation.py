import numpy as np
import pandas as pd

def calculate_clinical_metrics(preds, targets):
    """
    Calculates comprehensive clinical metrics for Blood Pressure evaluation.
    Matches ISO 81060-2:2018 and AAMI standards.
    """
    errors = preds - targets
    abs_errors = np.abs(errors)
    
    metrics = {
        'MAE': np.mean(abs_errors),
        'ME': np.mean(errors),
        'SD': np.std(errors),
        'Within_5': np.mean(abs_errors <= 5.0) * 100,
        'Within_10': np.mean(abs_errors <= 10.0) * 100,
        'Within_15': np.mean(abs_errors <= 15.0) * 100
    }
    return metrics

def format_metrics_row(model_name, sys_metrics, dia_metrics):
    """Formats metrics for printing in a table."""
    return {
        'Model': model_name.upper(),
        'Sys MAE': f"{sys_metrics['MAE']:.2f}",
        'Sys ME±SD': f"{sys_metrics['ME']:.2f}±{sys_metrics['SD']:.2f}",
        'Sys <5/10/15': f"{sys_metrics['Within_5']:.0f}/{sys_metrics['Within_10']:.0f}/{sys_metrics['Within_15']:.0f}%",
        'Dia MAE': f"{dia_metrics['MAE']:.2f}",
        'Dia ME±SD': f"{dia_metrics['ME']:.2f}±{dia_metrics['SD']:.2f}",
        'Dia <5/10/15': f"{dia_metrics['Within_5']:.0f}/{dia_metrics['Within_10']:.0f}/{dia_metrics['Within_15']:.0f}%"
    }
