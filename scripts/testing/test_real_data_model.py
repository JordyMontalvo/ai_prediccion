#!/usr/bin/env python3
"""
Test Real Data MLM Leadership Model
This script tests the model trained with real MongoDB data.
"""

import pickle
import pandas as pd
import numpy as np
from datetime import datetime

def test_real_data_model():
    """Test the model trained with real data"""
    print("🧪 PROBANDO MODELO CON DATOS REALES")
    print("=" * 50)
    
    try:
        # Load the real data model
        with open('../../models/mlm_leadership_model_real_data.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        scaler = model_data['scaler']
        feature_columns = model_data['feature_columns']
        
        print("✅ Modelo cargado exitosamente")
        print(f"Tipo de modelo: {type(model).__name__}")
        print(f"Features disponibles: {len(feature_columns)}")
        print(f"Fecha de entrenamiento: {model_data.get('training_date', 'N/A')}")
        
        # Show data summary
        if 'data_summary' in model_data:
            summary = model_data['data_summary']
            print(f"\n📊 RESUMEN DE DATOS:")
            print(f"   Total usuarios: {summary['total_users']}")
            print(f"   Features utilizadas: {summary['features_count']}")
            print(f"   Distribución de clases: {summary['class_distribution']}")
        
        # Load real features data
        features_df = pd.read_csv('../../data/mlm_features_real_data.csv')
        print(f"\n📈 DATOS REALES CARGADOS:")
        print(f"   Usuarios: {len(features_df)}")
        print(f"   Features: {len(features_df.columns)}")
        
        # Show sample predictions
        print(f"\n🎯 PREDICCIONES DE MUESTRA:")
        
        # Get some real users
        sample_users = features_df.head(5)
        
        for idx, user in sample_users.iterrows():
            try:
                # Prepare features for prediction
                user_features = user[feature_columns].values.reshape(1, -1)
                
                # Scale features
                user_features_scaled = scaler.transform(user_features)
                
                # Make prediction
                prediction = model.predict(user_features_scaled)[0]
                prediction_proba = model.predict_proba(user_features_scaled)[0]
                
                # Map prediction to level (only 2 classes: Medio and Alto)
                level_mapping = {0: 'Medio', 1: 'Alto'}
                leadership_level = level_mapping.get(prediction, 'Medio')
                
                # Get probability
                probability = prediction_proba[prediction]
                
                print(f"\n   Usuario {idx + 1}:")
                print(f"     ID: {user['user_id']}")
                print(f"     Plan: {user['plan_level']}")
                print(f"     Red: {user['network_size']} personas")
                print(f"     Transacciones: {user['total_transactions']}")
                print(f"     Score de liderazgo: {user['leadership_score']}")
                print(f"     Predicción IA: {leadership_level}")
                print(f"     Probabilidad: {probability:.3f}")
                print(f"     Probabilidades: Medio={prediction_proba[0]:.3f}, Alto={prediction_proba[1]:.3f}")
            except Exception as e:
                print(f"\n   Usuario {idx + 1}: Error - {e}")
                continue
        
        # Show feature importance (if Random Forest)
        if hasattr(model, 'feature_importances_'):
            print(f"\n🔍 IMPORTANCIA DE FEATURES:")
            feature_importance = pd.DataFrame({
                'feature': feature_columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("   Top 10 features más importantes:")
            for idx, row in feature_importance.head(10).iterrows():
                print(f"     {row['feature']}: {row['importance']:.4f}")
        
        # Show statistics
        print(f"\n📊 ESTADÍSTICAS DEL MODELO:")
        predictions = []
        for _, user in features_df.iterrows():
            user_features = user[feature_columns].values.reshape(1, -1)
            user_features_scaled = scaler.transform(user_features)
            pred = model.predict(user_features_scaled)[0]
            predictions.append(pred)
        
        predictions = np.array(predictions)
        unique_predictions = np.unique(predictions)
        print(f"   Clases únicas predichas: {unique_predictions}")
        for pred_class in unique_predictions:
            count = np.sum(predictions == pred_class)
            print(f"   Clase {pred_class}: {count} usuarios")
        
        print(f"\n✅ PRUEBA COMPLETADA EXITOSAMENTE!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    test_real_data_model() 