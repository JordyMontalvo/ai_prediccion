#!/usr/bin/env python3
"""
Script de monitoreo del modelo MLM
Monitorea el rendimiento del modelo y genera reportes
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def check_model_performance():
    """Verificar el rendimiento del modelo"""
    print("=== Monitoreo del Modelo MLM ===")
    
    # Verificar archivos del modelo
    model_files = [
        'models/mlm_leadership_model_real_data.pkl',
        'data/mlm_features.csv'
    ]
    
    for file_path in model_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✅ {file_path} - {file_size:.2f} MB")
        else:
            print(f"❌ {file_path} - No encontrado")
    
    # Verificar directorio de resultados
    if os.path.exists('results/'):
        result_files = os.listdir('results/')
        print(f"📁 Archivos de resultados: {len(result_files)}")
        for file in result_files:
            print(f"  - {file}")
    else:
        print("❌ Directorio de resultados no encontrado")

def generate_performance_report():
    """Generar reporte de rendimiento"""
    print("\n=== Generando Reporte de Rendimiento ===")
    
    # Crear directorio de resultados si no existe
    os.makedirs('results', exist_ok=True)
    
    # Generar reporte básico
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_status': 'Active' if os.path.exists('models/mlm_leadership_model_real_data.pkl') else 'Inactive',
        'data_status': 'Available' if os.path.exists('data/mlm_features.csv') else 'Unavailable',
        'last_update': datetime.now().strftime('%Y-%m-%d')
    }
    
    # Guardar reporte
    report_df = pd.DataFrame([report])
    report_df.to_csv('results/performance_report.csv', index=False)
    
    print("✅ Reporte de rendimiento generado: results/performance_report.csv")

if __name__ == "__main__":
    check_model_performance()
    generate_performance_report()
