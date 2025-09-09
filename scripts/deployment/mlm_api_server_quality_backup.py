#!/usr/bin/env python3
"""
MLM Leadership Prediction API Server - Modelo de Calidad de Red
Servidor API para predicciones basadas en calidad de directos y activación mensual.
"""

import os
import pickle
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

class MLMModelAPIQuality:
    """API para modelo MLM basado en calidad de red"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.load_model()
    
    def load_model(self):
        """Cargar el modelo de calidad de red desde .pkl"""
        try:
            # Detectar la ruta correcta del modelo de calidad
            current_dir = os.path.dirname(__file__)
            
            # Intentar diferentes rutas posibles
            possible_paths = [
                os.path.join(current_dir, '../../models/mlm_leadership_model_network_quality.pkl'),
                os.path.join(current_dir, '../models/mlm_leadership_model_network_quality.pkl'),
                os.path.join(current_dir, 'models/mlm_leadership_model_network_quality.pkl'),
                'models/mlm_leadership_model_network_quality.pkl',
                'mlm_leadership_model_network_quality.pkl'
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                raise FileNotFoundError(f"No se encontró el modelo de calidad en ninguna de las rutas: {possible_paths}")
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Extraer componentes del diccionario
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.model_info = {
                'type': model_data.get('model_type', 'Network_Quality'),
                'focus': model_data.get('focus', 'Calidad de directos'),
                'key_variables': model_data.get('key_variables', []),
                'training_date': model_data.get('training_date'),
                'data_summary': model_data.get('data_summary', {})
            }
            
            logger.info(f"✅ Modelo de CALIDAD DE RED cargado desde {model_path}")
            logger.info(f"📊 Features esperadas: {len(self.feature_columns)} columnas")
            logger.info(f"🔧 Tipo de modelo: {type(self.model).__name__}")
            logger.info(f"🎯 Enfoque: {self.model_info['focus']}")
            
        except Exception as e:
            logger.error(f"❌ Error cargando modelo de calidad: {e}")
            raise
    
    def prepare_features(self, features_dict):
        """Preparar features para el modelo de calidad"""
        try:
            # Crear DataFrame con las columnas esperadas
            features_df = pd.DataFrame([features_dict])
            
            # Asegurar que todas las columnas estén presentes
            for col in self.feature_columns:
                if col not in features_df.columns:
                    features_df[col] = 0
            
            # Seleccionar solo las columnas esperadas en el orden correcto
            features_df = features_df[self.feature_columns]
            
            # Convertir a numpy array
            features_array = features_df.values
            
            logger.info(f"✅ Features de calidad preparadas: {features_array.shape}")
            return features_array
            
        except Exception as e:
            logger.error(f"❌ Error preparando features de calidad: {e}")
            raise
    
    def predict(self, features_dict):
        """Realizar predicción basada en calidad de red"""
        try:
            # Preparar features
            features_array = self.prepare_features(features_dict)
            
            # Escalar features usando el scaler guardado
            features_scaled = self.scaler.transform(features_array)
            
            # Realizar predicción
            prediction = self.model.predict(features_scaled)[0]
            prediction_proba = self.model.predict_proba(features_scaled)[0]
            
            # Mapear predicción a nivel de liderazgo (3 clases: Bajo, Medio, Alto)
            level_mapping = {0: 'Bajo', 1: 'Medio', 2: 'Alto'}
            leadership_level = level_mapping.get(prediction, 'Bajo')
            
            # Obtener probabilidad del nivel predicho
            probability = prediction_proba[prediction]
            
            # Análisis de calidad específico
            quality_analysis = self._analyze_quality_factors(features_dict)
            
            result = {
                'prediction': int(prediction),
                'leadership_level': leadership_level,
                'probability': float(probability),
                'probabilities': {
                    'Bajo': float(prediction_proba[0]),
                    'Medio': float(prediction_proba[1]),
                    'Alto': float(prediction_proba[2])
                },
                'quality_analysis': quality_analysis,
                'model_info': {
                    'algorithm': type(self.model).__name__,
                    'features_used': len(self.feature_columns),
                    'model_type': 'Network_Quality',
                    'focus': 'Calidad de directos vs Cantidad',
                    'prediction_timestamp': datetime.now().isoformat()
                }
            }
            
            logger.info(f"✅ Predicción de CALIDAD realizada: {leadership_level} (prob: {probability:.3f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error en predicción de calidad: {e}")
            raise
    
    def _analyze_quality_factors(self, features_dict):
        """Analyze quality factors for better interpretation"""
        analysis = {}
        
        # Análisis de directos
        total_directs = features_dict.get('children_count', 0)
        direct_affiliates = features_dict.get('direct_affiliates_count', 0)
        monthly_activating = features_dict.get('direct_monthly_activations', 0)
        productivity_ratio = features_dict.get('direct_productivity_ratio', 0)
        
        analysis['direct_analysis'] = {
            'total_directos': total_directs,
            'directos_afiliados': direct_affiliates,
            'directos_activos_mensual': monthly_activating,
            'ratio_productividad': f"{productivity_ratio:.2%}",
            'calidad_directos': 'Alta' if productivity_ratio >= 0.5 else 'Media' if productivity_ratio >= 0.2 else 'Baja'
        }
        
        # Análisis personal
        personal_activations = features_dict.get('personal_monthly_activations', 0)
        personal_consistency = features_dict.get('personal_activation_consistency', 0)
        months_activated = features_dict.get('months_activated', 0)
        
        analysis['personal_analysis'] = {
            'activaciones_mensuales': personal_activations,
            'consistencia_activacion': f"{personal_consistency:.2%}",
            'meses_con_activacion': months_activated,
            'disciplina_personal': 'Alta' if personal_consistency >= 0.8 else 'Media' if personal_consistency >= 0.5 else 'Baja'
        }
        
        # Análisis de red
        network_quality = features_dict.get('network_quality_score', 0)
        productive_network = features_dict.get('productive_network_size', 0)
        
        analysis['network_analysis'] = {
            'calidad_red_score': f"{network_quality:.1f}/100",
            'red_productiva_tamaño': productive_network,
            'calidad_general': 'Alta' if network_quality >= 70 else 'Media' if network_quality >= 40 else 'Baja'
        }
        
        # Recomendaciones
        recommendations = []
        
        if productivity_ratio < 0.3:
            recommendations.append("Enfocar en capacitar directos para que se afilien y activen")
        
        if personal_consistency < 0.5:
            recommendations.append("Mejorar disciplina personal de activación mensual")
        
        if monthly_activating == 0:
            recommendations.append("Trabajar en activar al menos 1-2 directos mensualmente")
        
        if network_quality < 40:
            recommendations.append("Enfocar en calidad de red antes que en crecimiento")
        
        analysis['recommendations'] = recommendations
        
        return analysis

# Inicializar modelo de calidad
mlm_model_quality = MLMModelAPIQuality()

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de salud del servidor de calidad"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': mlm_model_quality.model is not None,
        'features_count': len(mlm_model_quality.feature_columns) if mlm_model_quality.feature_columns else 0,
        'model_type': 'Network_Quality',
        'focus': 'Calidad de directos vs Cantidad',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_leadership():
    """Endpoint principal de predicción basada en calidad"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar predicción
        result = mlm_model_quality.predict(data)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /predict de calidad: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Endpoint para predicciones en lote basadas en calidad"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data or 'users' not in data:
            return jsonify({'error': 'No se proporcionaron usuarios'}), 400
        
        users = data['users']
        results = []
        
        for user_features in users:
            try:
                result = mlm_model_quality.predict(user_features)
                results.append({
                    'user_id': user_features.get('user_id'),
                    'prediction': result
                })
            except Exception as e:
                logger.error(f"❌ Error prediciendo usuario {user_features.get('user_id')}: {e}")
                results.append({
                    'user_id': user_features.get('user_id'),
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'data': {
                'predictions': results,
                'total_processed': len(results),
                'timestamp': datetime.now().isoformat()
            }
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /predict/batch de calidad: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/analyze/quality', methods=['POST'])
def analyze_quality():
    """Endpoint específico para análisis de calidad de red"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar análisis de calidad
        quality_analysis = mlm_model_quality._analyze_quality_factors(data)
        
        return jsonify({
            'success': True,
            'data': {
                'quality_analysis': quality_analysis,
                'user_id': data.get('user_id'),
                'timestamp': datetime.now().isoformat()
            }
        })
        
    except Exception as e:
        logger.error(f"❌ Error en análisis de calidad: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/model/info', methods=['GET'])
def model_info():
    """Información del modelo de calidad"""
    return jsonify({
        'model_type': type(mlm_model_quality.model).__name__,
        'features_count': len(mlm_model_quality.feature_columns),
        'feature_columns': mlm_model_quality.feature_columns,
        'model_loaded': mlm_model_quality.model is not None,
        'model_info': mlm_model_quality.model_info,
        'key_focus': 'Calidad de directos vs Cantidad',
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("🚀 Iniciando MLM API Server - Modelo de CALIDAD DE RED")
    print("📍 Puerto: 5002")
    print("🎯 Enfoque: Calidad de directos vs Cantidad")
    print("📊 Variables clave:")
    print("   - Directos que se afilian Y se activan mensualmente")
    print("   - Consistencia de activación personal")
    print("   - Ratio de productividad de directos")
    print("   - Score de calidad de red")
    print("")
    print("🔗 Endpoints disponibles:")
    print("   - GET  /health")
    print("   - POST /predict")
    print("   - POST /predict/batch")
    print("   - POST /analyze/quality")
    print("   - GET  /model/info")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5002, debug=False) 