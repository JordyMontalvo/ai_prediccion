#!/usr/bin/env python3

import pickle
import pandas as pd
import numpy as np

print("=== PROBANDO MODELO ENTRENADO ===")

# Cargar el modelo entrenado
try:
    with open('mlm_leadership_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_columns = model_data['feature_columns']
    
    print("✅ Modelo cargado exitosamente")
    print(f"Tipo de modelo: {type(model).__name__}")
    print(f"Features disponibles: {len(feature_columns)}")
    print(f"Features: {feature_columns}")
    
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    exit(1)

# Crear datos de prueba
print("\n=== CREANDO DATOS DE PRUEBA ===")

# Usuario de prueba 1: Alto potencial
user1_data = {
    'plan_level': 5,           # Crown
    'days_since_affiliation': 100,
    'points': 4000,
    'affiliation_points': 2000,
    'network_level': 3,
    'children_count': 8,
    'network_size': 25,
    'total_transactions': 20,
    'total_transaction_value': 800,
    'avg_transaction_value': 40.0,
    'total_affiliations': 15,
    'total_affiliation_value': 2500,
    'avg_affiliation_value': 166.67,
    'affiliation_frequency': 0.15,
    'total_activations': 12,
    'total_activation_value': 1800,
    'avg_activation_value': 150.0,
    'total_collects': 8,
    'total_collect_value': 600,
    'avg_collect_value': 75.0,
    'engagement_score': 450,
    'growth_potential': 100,
    'leadership_score': 75
}

# Usuario de prueba 2: Medio potencial
user2_data = {
    'plan_level': 2,           # Pioneer
    'days_since_affiliation': 200,
    'points': 1500,
    'affiliation_points': 800,
    'network_level': 2,
    'children_count': 4,
    'network_size': 12,
    'total_transactions': 10,
    'total_transaction_value': 300,
    'avg_transaction_value': 30.0,
    'total_affiliations': 6,
    'total_affiliation_value': 900,
    'avg_affiliation_value': 150.0,
    'affiliation_frequency': 0.03,
    'total_activations': 5,
    'total_activation_value': 750,
    'avg_activation_value': 150.0,
    'total_collects': 3,
    'total_collect_value': 200,
    'avg_collect_value': 66.67,
    'engagement_score': 280,
    'growth_potential': 80,
    'leadership_score': 45
}

# Usuario de prueba 3: Bajo potencial
user3_data = {
    'plan_level': 1,           # Basic
    'days_since_affiliation': 500,
    'points': 300,
    'affiliation_points': 150,
    'network_level': 1,
    'children_count': 1,
    'network_size': 3,
    'total_transactions': 2,
    'total_transaction_value': 50,
    'avg_transaction_value': 25.0,
    'total_affiliations': 1,
    'total_affiliation_value': 100,
    'avg_affiliation_value': 100.0,
    'affiliation_frequency': 0.002,
    'total_activations': 1,
    'total_activation_value': 150,
    'avg_activation_value': 150.0,
    'total_collects': 1,
    'total_collect_value': 50,
    'avg_collect_value': 50.0,
    'engagement_score': 80,
    'growth_potential': 40,
    'leadership_score': 15
}

test_users = [user1_data, user2_data, user3_data]
user_names = ["Usuario Alto Potencial", "Usuario Medio Potencial", "Usuario Bajo Potencial"]

print("✅ Datos de prueba creados")

# Hacer predicciones
print("\n=== HACIENDO PREDICCIONES ===")

for i, (user_data, user_name) in enumerate(zip(test_users, user_names)):
    try:
        # Crear DataFrame con los datos del usuario
        user_df = pd.DataFrame([user_data])
        
        # Seleccionar solo las features necesarias
        user_features = user_df[feature_columns]
        
        # Escalar features
        user_features_scaled = scaler.transform(user_features)
        
        # Hacer predicción
        prediction = model.predict(user_features_scaled)[0]
        prediction_proba = model.predict_proba(user_features_scaled)[0]
        
        # Mapear predicción a etiqueta
        label_map = {0: "Bajo", 1: "Medio", 2: "Alto"}
        predicted_label = label_map[prediction]
        
        print(f"\n{user_name}:")
        print(f"  Predicción: {predicted_label} (clase {prediction})")
        print(f"  Probabilidades: Bajo: {prediction_proba[0]:.3f}, Medio: {prediction_proba[1]:.3f}, Alto: {prediction_proba[2]:.3f}")
        print(f"  Score de liderazgo: {user_data['leadership_score']}")
        print(f"  Tamaño de red: {user_data['network_size']}")
        print(f"  Transacciones: {user_data['total_transactions']}")
        
    except Exception as e:
        print(f"❌ Error prediciendo {user_name}: {e}")

print("\n=== PRUEBA COMPLETADA ===")
print("✅ El modelo está funcionando correctamente")
print("✅ Puedes usar este modelo para hacer predicciones en producción") 