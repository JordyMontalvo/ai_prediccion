#!/usr/bin/env python3
"""
MLM Leadership Prediction API Server - Modelo Sintético
Servidor API para predicciones de liderazgo MLM usando el modelo con datos sintéticos.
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

class MLMModelAPISynthetic:
    """API para modelo MLM con datos sintéticos"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.load_model()
    
    def load_model(self):
        """Cargar el modelo entrenado desde .pkl"""
        try:
            # Detectar la ruta correcta del modelo sintético
            current_dir = os.path.dirname(__file__)
            
            # Intentar diferentes rutas posibles para el modelo sintético
            possible_paths = [
                os.path.join(current_dir, '../../models/mlm_leadership_model.pkl'),  # Desde deployment/
                os.path.join(current_dir, '../models/mlm_leadership_model.pkl'),     # Desde scripts/
                os.path.join(current_dir, 'models/mlm_leadership_model.pkl'),        # Desde raíz
                'models/mlm_leadership_model.pkl',                                   # Relativo a raíz
                'mlm_leadership_model.pkl'                                          # En raíz
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                raise FileNotFoundError(f"No se encontró el modelo sintético en ninguna de las rutas: {possible_paths}")
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Extraer componentes del diccionario
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            
            logger.info(f"✅ Modelo SINTÉTICO cargado exitosamente desde {model_path}")
            logger.info(f"📊 Features esperadas: {len(self.feature_columns)} columnas")
            logger.info(f"🔧 Tipo de modelo: {type(self.model).__name__}")
            
        except Exception as e:
            logger.error(f"❌ Error cargando modelo sintético: {e}")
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
        """Realizar predicción con el modelo sintético"""
        try:
            # Preparar features
            features_array = self.prepare_features(features_dict)
            
            # Escalar features usando el scaler guardado
            features_scaled = self.scaler.transform(features_array)
            
            # Realizar predicción
            prediction = self.model.predict(features_scaled)[0]
            prediction_proba = self.model.predict_proba(features_scaled)[0]
            
            # Mapear predicción a nivel de liderazgo (modelo sintético: 3 clases)
            level_mapping = {0: 'Bajo', 1: 'Medio', 2: 'Alto'}
            leadership_level = level_mapping.get(prediction, 'Bajo')
            
            # Obtener probabilidad del nivel predicho
            probability = prediction_proba[prediction]
            
            result = {
                'prediction': int(prediction),
                'leadership_level': leadership_level,
                'probability': float(probability),
                'probabilities': {
                    'Bajo': float(prediction_proba[0]),
                    'Medio': float(prediction_proba[1]),
                    'Alto': float(prediction_proba[2])
                },
                'model_info': {
                    'algorithm': type(self.model).__name__,
                    'features_used': len(self.feature_columns),
                    'model_type': 'Synthetic',
                    'prediction_timestamp': datetime.now().isoformat()
                }
            }
            
            logger.info(f"✅ Predicción SINTÉTICA realizada: {leadership_level} (prob: {probability:.3f})")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error en predicción sintética: {e}")
            raise

# Inicializar modelo sintético
mlm_model_synthetic = MLMModelAPISynthetic()

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de salud del servidor sintético"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': mlm_model_synthetic.model is not None,
        'features_count': len(mlm_model_synthetic.feature_columns) if mlm_model_synthetic.feature_columns else 0,
        'model_type': 'Synthetic',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_leadership():
    """Endpoint principal de predicción sintética"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar predicción
        result = mlm_model_synthetic.predict(data)
        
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
    """Endpoint para predicciones en lote sintéticas"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data or 'users' not in data:
            return jsonify({'error': 'No se proporcionaron usuarios'}), 400
        
        users = data['users']
        results = []
        
        for user_features in users:
            try:
                result = mlm_model_synthetic.predict(user_features)
                results.append(result)
            except Exception as e:
                logger.error(f"❌ Error en predicción de usuario: {e}")
                results.append({'error': str(e)})
        
        return jsonify({
            'success': True,
            'data': results,
            'total_predictions': len(results)
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /predict/batch: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/compare', methods=['POST'])
def compare_models():
    """Endpoint para comparar predicciones entre modelos"""
    try:
        # Obtener datos de la request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No se proporcionaron datos'}), 400
        
        # Realizar predicción con modelo sintético
        synthetic_result = mlm_model_synthetic.predict(data)
        
        return jsonify({
            'success': True,
            'data': {
                'synthetic_model': synthetic_result,
                'note': 'Para comparar con modelo real, usa el endpoint /compare en el servidor real'
            }
        })
        
    except Exception as e:
        logger.error(f"❌ Error en endpoint /compare: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("🚀 Iniciando MLM API Server - Modelo SINTÉTICO")
    print("📍 Puerto: 5001")
    print("🔗 Endpoints disponibles:")
    print("   - GET  /health")
    print("   - POST /predict")
    print("   - POST /predict/batch")
    print("   - POST /compare")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5001, debug=False) 