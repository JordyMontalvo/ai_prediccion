#!/usr/bin/env python3
"""
MLM Leadership Prediction API Server
Servidor API para el modelo de IA entrenado (.pkl)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Permitir CORS para integración con admin panel

class MLMModelAPI:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.load_model()
    
    def load_model(self):
        """Cargar el modelo entrenado desde .pkl"""
        try:
            # Detectar la ruta correcta del modelo
            current_dir = os.path.dirname(__file__)
            
            # Intentar diferentes rutas posibles
            possible_paths = [
                os.path.join(current_dir, '../../models/mlm_leadership_model_real_data.pkl'),  # Desde deployment/
                os.path.join(current_dir, '../models/mlm_leadership_model_real_data.pkl'),     # Desde scripts/
                os.path.join(current_dir, 'models/mlm_leadership_model_real_data.pkl'),        # Desde raíz
                'models/mlm_leadership_model_real_data.pkl',                                   # Relativo a raíz
                'mlm_leadership_model_real_data.pkl'                                          # En raíz
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                raise FileNotFoundError(f"No se encontró el modelo en ninguna de las rutas: {possible_paths}")
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Extraer componentes del diccionario
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            
            logger.info(f"✅ Modelo cargado exitosamente desde {model_path}")
            logger.info(f"📊 Features esperadas: {len(self.feature_columns)} columnas")
            logger.info(f"🔧 Tipo de modelo: {type(self.model).__name__}")
            
        except Exception as e:
            logger.error(f"❌ Error cargando modelo: {e}")
            raise
    
    def prepare_features(self, features_dict):
        """Preparar features para el modelo"""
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
            
            logger.info(f"✅ Features preparadas: {features_array.shape}")
            return features_array
            
        except Exception as e:
            logger.error(f"❌ Error preparando features: {e}")
            raise
    
    def predict(self, features_dict):
        """Realizar predicción con el modelo"""
        try:
            # Preparar features
            features_array = self.prepare_features(features_dict)
            
            # Escalar features usando el scaler guardado
            features_scaled = self.scaler.transform(features_array)
            
            # Realizar predicción
            prediction = self.model.predict(features_scaled)[0]
            prediction_proba = self.model.predict_proba(features_scaled)[0]
            
            # Mapear predicción a nivel de liderazgo (modelo real: clases 1 y 2)
            level_mapping = {1: 'Medio', 2: 'Alto'}
            leadership_level = level_mapping.get(prediction, 'Medio')
            
            # Obtener probabilidad del nivel predicho
            probability = prediction_proba[prediction]
            
            result = {
                'prediction': int(prediction),
                'leadership_level': leadership_level,
                'probability': float(probability),
                'probabilities': {
                    'Medio': float(prediction_proba[0]),  # índice 0 = clase 1
                    'Alto': float(prediction_proba[1])    # índice 1 = clase 2
                },
                'model_info': {
                    'algorithm': type(self.model).__name__,
                    'features_used': len(self.feature_columns),
                    'model_type': 'Real',
                    'prediction_timestamp': datetime.now().isoformat()
                }
            }
            
            logger.info(f"✅ Predicción realizada: {leadership_level} (prob: {probability:.3f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error en predicción: {e}")
            raise

# Inicializar modelo
mlm_model = MLMModelAPI()

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de salud del servidor"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': mlm_model.model is not None,
        'features_count': len(mlm_model.feature_columns) if mlm_model.feature_columns else 0,
        'model_type': 'Real',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_leadership():
    """Endpoint principal de predicción"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar predicción
        result = mlm_model.predict(data)
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /predict: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Endpoint para predicciones en lote"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data or 'users' not in data:
            return jsonify({'error': 'No se proporcionaron usuarios'}), 400
        
        users = data['users']
        results = []
        
        for user_features in users:
            try:
                result = mlm_model.predict(user_features)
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
        logger.error(f"❌ Error en endpoint /predict/batch: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/model/info', methods=['GET'])
def model_info():
    """Información del modelo"""
    return jsonify({
        'model_type': type(mlm_model.model).__name__,
        'features_count': len(mlm_model.feature_columns),
        'feature_columns': mlm_model.feature_columns,
        'model_loaded': mlm_model.model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/compare', methods=['POST'])
def compare_models():
    """Endpoint para comparar predicciones entre modelos"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar predicción con modelo real
        real_result = mlm_model.predict(data)
        
        return jsonify({
            'success': True,
            'data': {
                'real_model': real_result,
                'note': 'Para comparar con modelo sintético, usa el endpoint /compare en el servidor sintético (puerto 5001)'
            }
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /compare: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    # Configuración del servidor
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"🚀 Iniciando servidor MLM API en puerto {port}")
    logger.info(f"🔧 Modo debug: {debug}")
    
    app.run(
        host='0.0.0.0',
        port=port,
        debug=debug
    ) 