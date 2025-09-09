#!/bin/bash

# Script para iniciar el servidor de IA MLM
# Servidor Python que sirve el modelo entrenado (.pkl)

echo "🤖 Iniciando servidor de IA MLM..."

# Verificar que estamos en el directorio correcto
if [ ! -f "mlm_api_server.py" ]; then
    echo "❌ Error: No se encontró mlm_api_server.py"
    echo "💡 Asegúrate de estar en el directorio ml-prediction"
    exit 1
fi

# Verificar que el modelo existe
if [ ! -f "mlm_leadership_model.pkl" ]; then
    echo "❌ Error: No se encontró mlm_leadership_model.pkl"
    echo "💡 Asegúrate de que el modelo esté entrenado"
    exit 1
fi

# Verificar que Python está instalado
if ! command -v python3 &> /dev/null; then
    echo "❌ Error: Python3 no está instalado"
    exit 1
fi

# Verificar que las dependencias están instaladas
echo "🔍 Verificando dependencias..."
python3 -c "import flask, pandas, numpy, pickle" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Error: Faltan dependencias de Python"
    echo "💡 Ejecuta: pip install flask pandas numpy"
    exit 1
fi

# Configurar variables de entorno
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export FLASK_ENV=production
export PORT=5000

echo "✅ Dependencias verificadas"
echo "🚀 Iniciando servidor en puerto 5000..."

# Iniciar el servidor
python3 mlm_api_server.py

echo "�� Servidor detenido" 