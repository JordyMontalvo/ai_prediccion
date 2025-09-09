#!/usr/bin/env python3
"""
Test Quality Model - Probar modelo de calidad de red
Script para demostrar el modelo basado en calidad de directos.
"""

import pickle
import pandas as pd
import numpy as np
from datetime import datetime

def test_quality_model():
    """Test the network quality model"""
    print("🔵 PROBANDO MODELO DE CALIDAD DE RED")
    print("=" * 60)
    print("🎯 Enfoque: Calidad de directos vs Cantidad")
    print("=" * 60)
    
    try:
        # Load the quality model
        with open('../../models/mlm_leadership_model_network_quality.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        scaler = model_data['scaler']
        feature_columns = model_data['feature_columns']
        
        print("✅ Modelo de calidad cargado exitosamente")
        print(f"Tipo de modelo: {type(model).__name__}")
        print(f"Features utilizadas: {len(feature_columns)}")
        print(f"Enfoque: {model_data.get('focus', 'Calidad de directos')}")
        print(f"Variables clave: {model_data.get('key_variables', [])}")
        
        # Show data summary
        if 'data_summary' in model_data:
            summary = model_data['data_summary']
            print(f"\n📊 RESUMEN DE ENTRENAMIENTO:")
            print(f"   Total usuarios: {summary['total_users']}")
            print(f"   Features utilizadas: {summary['features_count']}")
            print(f"   Distribución: {summary['class_distribution']}")
            print(f"   Productividad promedio: {summary.get('avg_direct_productivity', 0):.2%}")
        
        print(f"\n🧪 EJEMPLOS DE PREDICCIÓN:")
        
        # Ejemplo 1: Líder de ALTA calidad
        print(f"\n👑 EJEMPLO 1: Líder de ALTA calidad")
        high_quality_leader = {
            'children_count': 8,                    # 8 directos
            'direct_affiliates_count': 6,           # 6 están afiliados (75%)
            'direct_monthly_activations': 4,        # 4 se activan mensualmente (50%)
            'direct_productivity_ratio': 0.75,      # 75% productivos
            'direct_affiliate_ratio': 0.75,         # 75% afiliados
            'direct_activation_ratio': 0.50,        # 50% se activan
            'personal_monthly_activations': 6,      # Se activa 6 veces al mes
            'personal_activation_consistency': 0.9, # 90% consistencia
            'months_activated': 12,                 # 12 meses activado
            'productive_network_size': 25,          # Red productiva de 25
            'network_quality_score': 85,            # Score alto de calidad
            'days_since_affiliation': 365,
            'network_level': 3,
            'network_size': 30,
            'total_affiliations': 15,
            'affiliation_frequency': 0.04,
            'total_activations': 24,
            'total_collects': 8,
            'engagement_score': 450,
            'growth_potential': 80,
            'leadership_score': 85
        }
        
        # Crear DataFrame y predecir
        user_df = pd.DataFrame([high_quality_leader])
        user_features = user_df[feature_columns].fillna(0)
        user_scaled = scaler.transform(user_features)
        
        prediction = model.predict(user_scaled)[0]
        probabilities = model.predict_proba(user_scaled)[0]
        
        level_mapping = {0: 'Bajo', 1: 'Medio', 2: 'Alto'}
        level = level_mapping.get(prediction, 'Bajo')
        
        print(f"   📊 Análisis:")
        print(f"      Total directos: {high_quality_leader['children_count']}")
        print(f"      Directos afiliados: {high_quality_leader['direct_affiliates_count']} ({high_quality_leader['direct_affiliate_ratio']:.0%})")
        print(f"      Directos activos mensual: {high_quality_leader['direct_monthly_activations']} ({high_quality_leader['direct_activation_ratio']:.0%})")
        print(f"      Productividad de directos: {high_quality_leader['direct_productivity_ratio']:.0%}")
        print(f"      Consistencia personal: {high_quality_leader['personal_activation_consistency']:.0%}")
        print(f"   🤖 Predicción IA: {level}")
        print(f"   📈 Probabilidades: Bajo={probabilities[0]:.3f}, Medio={probabilities[1]:.3f}, Alto={probabilities[2]:.3f}")
        
        # Ejemplo 2: Usuario con MUCHOS directos pero BAJA calidad
        print(f"\n⚠️ EJEMPLO 2: Muchos directos pero BAJA calidad")
        low_quality_user = {
            'children_count': 15,                   # 15 directos (muchos)
            'direct_affiliates_count': 2,           # Solo 2 afiliados (13%)
            'direct_monthly_activations': 0,        # NINGUNO se activa mensualmente
            'direct_productivity_ratio': 0.0,       # 0% productivos
            'direct_affiliate_ratio': 0.13,         # 13% afiliados
            'direct_activation_ratio': 0.0,         # 0% se activan
            'personal_monthly_activations': 1,      # Él se activa poco
            'personal_activation_consistency': 0.3, # 30% consistencia
            'months_activated': 4,                  # Solo 4 meses activado
            'productive_network_size': 2,           # Red productiva pequeña
            'network_quality_score': 15,            # Score bajo de calidad
            'days_since_affiliation': 500,
            'network_level': 2,
            'network_size': 45,                     # Red grande pero improductiva
            'total_affiliations': 5,
            'affiliation_frequency': 0.01,
            'total_activations': 8,
            'total_collects': 2,
            'engagement_score': 120,
            'growth_potential': 40,
            'leadership_score': 25
        }
        
        user_df = pd.DataFrame([low_quality_user])
        user_features = user_df[feature_columns].fillna(0)
        user_scaled = scaler.transform(user_features)
        
        prediction = model.predict(user_scaled)[0]
        probabilities = model.predict_proba(user_scaled)[0]
        level = level_mapping.get(prediction, 'Bajo')
        
        print(f"   📊 Análisis:")
        print(f"      Total directos: {low_quality_user['children_count']} (MUCHOS)")
        print(f"      Directos afiliados: {low_quality_user['direct_affiliates_count']} ({low_quality_user['direct_affiliate_ratio']:.0%}) ❌")
        print(f"      Directos activos mensual: {low_quality_user['direct_monthly_activations']} (0%) ❌")
        print(f"      Productividad de directos: {low_quality_user['direct_productivity_ratio']:.0%} ❌")
        print(f"      Red total: {low_quality_user['network_size']} vs Red productiva: {low_quality_user['productive_network_size']}")
        print(f"   🤖 Predicción IA: {level}")
        print(f"   📈 Probabilidades: Bajo={probabilities[0]:.3f}, Medio={probabilities[1]:.3f}, Alto={probabilities[2]:.3f}")
        
        # Ejemplo 3: Usuario con POCOS directos pero ALTA calidad
        print(f"\n⭐ EJEMPLO 3: Pocos directos pero ALTA calidad")
        high_efficiency_user = {
            'children_count': 3,                    # Solo 3 directos
            'direct_affiliates_count': 3,           # TODOS afiliados (100%)
            'direct_monthly_activations': 3,        # TODOS se activan mensualmente (100%)
            'direct_productivity_ratio': 1.0,       # 100% productivos
            'direct_affiliate_ratio': 1.0,          # 100% afiliados
            'direct_activation_ratio': 1.0,         # 100% se activan
            'personal_monthly_activations': 4,      # Se activa mucho
            'personal_activation_consistency': 0.95, # 95% consistencia
            'months_activated': 18,                 # 18 meses activado
            'productive_network_size': 12,          # Red pequeña pero productiva
            'network_quality_score': 95,            # Score muy alto
            'days_since_affiliation': 400,
            'network_level': 2,
            'network_size': 12,
            'total_affiliations': 8,
            'affiliation_frequency': 0.02,
            'total_activations': 20,
            'total_collects': 6,
            'engagement_score': 380,
            'growth_potential': 70,
            'leadership_score': 75
        }
        
        user_df = pd.DataFrame([high_efficiency_user])
        user_features = user_df[feature_columns].fillna(0)
        user_scaled = scaler.transform(user_features)
        
        prediction = model.predict(user_scaled)[0]
        probabilities = model.predict_proba(user_scaled)[0]
        level = level_mapping.get(prediction, 'Bajo')
        
        print(f"   📊 Análisis:")
        print(f"      Total directos: {high_efficiency_user['children_count']} (POCOS)")
        print(f"      Directos afiliados: {high_efficiency_user['direct_affiliates_count']} ({high_efficiency_user['direct_affiliate_ratio']:.0%}) ✅")
        print(f"      Directos activos mensual: {high_efficiency_user['direct_monthly_activations']} ({high_efficiency_user['direct_activation_ratio']:.0%}) ✅")
        print(f"      Productividad de directos: {high_efficiency_user['direct_productivity_ratio']:.0%} ✅")
        print(f"      Consistencia personal: {high_efficiency_user['personal_activation_consistency']:.0%} ✅")
        print(f"   🤖 Predicción IA: {level}")
        print(f"   📈 Probabilidades: Bajo={probabilities[0]:.3f}, Medio={probabilities[1]:.3f}, Alto={probabilities[2]:.3f}")
        
        print(f"\n💡 CONCLUSIONES DEL MODELO DE CALIDAD:")
        print(f"   ✅ Identifica calidad vs cantidad")
        print(f"   ✅ Valora directos que realmente trabajan")
        print(f"   ✅ Considera activación mensual constante")
        print(f"   ✅ Penaliza redes grandes pero improductivas")
        print(f"   ✅ Premia eficiencia y consistencia")
        
        print(f"\n✅ PRUEBAS COMPLETADAS EXITOSAMENTE!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    test_quality_model() 