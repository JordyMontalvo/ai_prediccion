#!/usr/bin/env python3

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

print("=== CREANDO DATOS DE ENTRENAMIENTO VARIADOS ===")

# Crear datos sintéticos más variados
np.random.seed(42)
random.seed(42)

# Generar 100 usuarios con diferentes características
users_data = []
for i in range(100):
    # Plan variado
    plan = random.choice(['basic', 'pioneer', 'master', 'diamond', 'crown'])
    plan_level = {'basic': 1, 'pioneer': 2, 'master': 3, 'diamond': 4, 'crown': 5}[plan]
    
    # Fechas variadas
    days_ago = random.randint(30, 1000)
    affiliation_date = datetime.now() - timedelta(days=days_ago)
    
    # Puntos variados
    points = random.randint(100, 5000)
    affiliation_points = random.randint(50, 2000)
    
    # Red variada
    network_level = random.randint(1, 5)
    children_count = random.randint(0, 10)
    network_size = random.randint(1, 50)
    
    # Transacciones variadas
    total_transactions = random.randint(1, 30)
    total_transaction_value = random.randint(10, 1000)
    avg_transaction_value = total_transaction_value / total_transactions
    
    # Afiliaciones variadas
    total_affiliations = random.randint(1, 20)
    total_affiliation_value = random.randint(50, 3000)
    avg_affiliation_value = total_affiliation_value / total_affiliations
    affiliation_frequency = total_affiliations / max(1, days_ago)
    
    # Activaciones variadas
    total_activations = random.randint(1, 15)
    total_activation_value = random.randint(100, 2000)
    avg_activation_value = total_activation_value / total_activations
    
    # Recolecciones variadas
    total_collects = random.randint(1, 10)
    total_collect_value = random.randint(25, 1000)
    avg_collect_value = total_collect_value / total_collects
    
    # Scores calculados
    engagement_score = (points + affiliation_points + total_transactions * 10) / 100
    growth_potential = min(120, random.randint(40, 120))
    
    # Calcular score de liderazgo
    leadership_score = 0
    
    # Network leadership (30 puntos)
    if network_size >= 20: leadership_score += 30
    elif network_size >= 10: leadership_score += 20
    elif network_size >= 5: leadership_score += 10
    
    # Transaction leadership (25 puntos)
    if total_transactions >= 15: leadership_score += 25
    elif total_transactions >= 8: leadership_score += 15
    elif total_transactions >= 3: leadership_score += 8
    
    # Affiliation leadership (20 puntos)
    if total_affiliations >= 10: leadership_score += 20
    elif total_affiliations >= 5: leadership_score += 12
    elif total_affiliations >= 2: leadership_score += 6
    
    # Engagement leadership (15 puntos)
    if engagement_score >= 500: leadership_score += 15
    elif engagement_score >= 200: leadership_score += 10
    elif engagement_score >= 100: leadership_score += 5
    
    # Growth potential (10 puntos)
    if growth_potential >= 80: leadership_score += 10
    elif growth_potential >= 60: leadership_score += 7
    elif growth_potential >= 40: leadership_score += 4
    
    # Crear etiqueta de liderazgo
    if leadership_score >= 70:
        leadership_label = 2  # Alto
    elif leadership_score >= 40:
        leadership_label = 1  # Medio
    else:
        leadership_label = 0  # Bajo
    
    user = {
        'user_id': f'user_{i+1}',
        'plan_level': plan_level,
        'days_since_affiliation': days_ago,
        'points': points,
        'affiliation_points': affiliation_points,
        'network_level': network_level,
        'children_count': children_count,
        'network_size': network_size,
        'total_transactions': total_transactions,
        'total_transaction_value': total_transaction_value,
        'avg_transaction_value': avg_transaction_value,
        'total_affiliations': total_affiliations,
        'total_affiliation_value': total_affiliation_value,
        'avg_affiliation_value': avg_affiliation_value,
        'affiliation_frequency': affiliation_frequency,
        'total_activations': total_activations,
        'total_activation_value': total_activation_value,
        'avg_activation_value': avg_activation_value,
        'total_collects': total_collects,
        'total_collect_value': total_collect_value,
        'avg_collect_value': avg_collect_value,
        'engagement_score': engagement_score,
        'growth_potential': growth_potential,
        'leadership_score': leadership_score,
        'leadership_label': leadership_label
    }
    
    users_data.append(user)

# Crear DataFrame
df = pd.DataFrame(users_data)

# Verificar distribución de clases
print(f"Total usuarios: {len(df)}")
print(f"Distribución de liderazgo:")
print(df['leadership_label'].value_counts().sort_index())

# Guardar archivo
filename = 'mlm_features_varied.csv'
df.to_csv(filename, index=False)
print(f"\n✅ Datos guardados en {filename}")
print(f"Tamaño del archivo: {len(df)} filas x {len(df.columns)} columnas")

# Mostrar estadísticas básicas
print("\n=== ESTADÍSTICAS BÁSICAS ===")
print(f"Score de liderazgo - Min: {df['leadership_score'].min()}, Max: {df['leadership_score'].max()}")
print(f"Tamaño de red - Min: {df['network_size'].min()}, Max: {df['network_size'].max()}")
print(f"Transacciones - Min: {df['total_transactions'].min()}, Max: {df['total_transactions'].max()}")
print(f"Afiliaciones - Min: {df['total_affiliations'].min()}, Max: {df['total_affiliations'].max()}")

print("\n=== DATOS LISTOS PARA ENTRENAMIENTO ===")
print("Ahora puedes ejecutar: python3 mlm_leadership_model.py") 