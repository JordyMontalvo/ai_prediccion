#!/bin/bash

# Script simple para iniciar el servidor de calidad de red

echo "🔵 Iniciando Servidor de Calidad de Red MLM..."
echo ""

# Cambiar al directorio del proyecto
cd /home/saywite/Documents/sifrah/ml-prediction

# Verificar que el modelo existe
if [ ! -f "models/mlm_leadership_model_network_quality.pkl" ]; then
    echo "❌ Error: No se encuentra el modelo de calidad"
    echo "   Ubicación esperada: models/mlm_leadership_model_network_quality.pkl"
    exit 1
fi

echo "✅ Modelo de calidad encontrado"
echo "📍 Puerto: 5002"
echo "🎯 Enfoque: Calidad de directos vs cantidad"
echo ""

# Iniciar servidor
echo "🚀 Iniciando servidor..."
python3 scripts/deployment/mlm_api_server_quality.py

echo ""
echo "�� Servidor detenido" 