#!/bin/bash

# Script de ejecución rápida para el análisis MLM
echo "=== MLM Leadership Prediction - Análisis Rápido ==="

# Activar entorno virtual
source venv/bin/activate

# Ejecutar análisis de datos
echo "📊 Ejecutando análisis de datos..."
python3 data_analyzer.py

# Ejecutar entrenamiento del modelo
echo "🤖 Entrenando modelo de ML..."
python3 mlm_leadership_model.py

# Ejecutar demostración
echo "🎯 Ejecutando demostración..."
python3 demo_prediction.py

echo "✅ Análisis completo finalizado!"
