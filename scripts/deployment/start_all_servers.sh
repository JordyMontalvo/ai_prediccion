#!/bin/bash

# Script para iniciar todos los servidores MLM API
# Modelo Real (Puerto 5000), Modelo Sintético (Puerto 5001), Modelo Calidad (Puerto 5002)

echo "🚀 Iniciando TODOS los servidores MLM API..."
echo ""

# Función para verificar si un puerto está en uso
check_port() {
    if lsof -Pi :$1 -sTCP:LISTEN -t >/dev/null 2>&1 ; then
        echo "❌ Puerto $1 ya está en uso"
        return 1
    else
        echo "✅ Puerto $1 disponible"
        return 0
    fi
}

# Verificar puertos
echo "🔍 Verificando puertos..."
check_port 5000
check_port 5001
check_port 5002

echo ""
echo "📊 Configuración de servidores:"
echo "   🟢 Modelo REAL (Datos MongoDB) - Puerto 5000"
echo "   🟡 Modelo SINTÉTICO (Datos generados) - Puerto 5001"
echo "   🔵 Modelo CALIDAD DE RED (Enfoque dueño) - Puerto 5002"
echo ""

# Cambiar al directorio correcto
cd /home/saywite/Documents/sifrah/ml-prediction/scripts/deployment

# Iniciar servidor del modelo real en segundo plano
echo "🟢 Iniciando servidor del modelo REAL (Puerto 5000)..."
python3 mlm_api_server.py > ../../logs/real_server.log 2>&1 &
REAL_PID=$!
echo "   PID: $REAL_PID"

# Esperar un momento
sleep 2

# Iniciar servidor del modelo sintético en segundo plano
echo "🟡 Iniciando servidor del modelo SINTÉTICO (Puerto 5001)..."
python3 mlm_api_server_synthetic.py > ../../logs/synthetic_server.log 2>&1 &
SYNTHETIC_PID=$!
echo "   PID: $SYNTHETIC_PID"

# Esperar un momento
sleep 2

# Iniciar servidor del modelo de calidad en segundo plano
echo "🔵 Iniciando servidor del modelo CALIDAD DE RED (Puerto 5002)..."
python3 mlm_api_server_quality.py > ../../logs/quality_server.log 2>&1 &
QUALITY_PID=$!
echo "   PID: $QUALITY_PID"

# Esperar un momento
sleep 3

echo ""
echo "✅ Todos los servidores iniciados correctamente!"
echo ""
echo "🔗 Endpoints disponibles:"
echo ""
echo "   🟢 Modelo REAL (Datos MongoDB):"
echo "      - Health: http://localhost:5000/health"
echo "      - Predict: http://localhost:5000/predict"
echo "      - Compare: http://localhost:5000/compare"
echo ""
echo "   🟡 Modelo SINTÉTICO (Datos generados):"
echo "      - Health: http://localhost:5001/health"
echo "      - Predict: http://localhost:5001/predict"
echo "      - Compare: http://localhost:5001/compare"
echo ""
echo "   🔵 Modelo CALIDAD DE RED (Enfoque del dueño):"
echo "      - Health: http://localhost:5002/health"
echo "      - Predict: http://localhost:5002/predict"
echo "      - Quality Analysis: http://localhost:5002/analyze/quality"
echo "      - Model Info: http://localhost:5002/model/info"
echo ""
echo "📝 Logs:"
echo "   - Real: logs/real_server.log"
echo "   - Synthetic: logs/synthetic_server.log"
echo "   - Quality: logs/quality_server.log"
echo ""
echo "🛑 Para detener TODOS los servidores:"
echo "   kill $REAL_PID $SYNTHETIC_PID $QUALITY_PID"
echo ""
echo "🔍 Para verificar estado de todos:"
echo "   curl http://localhost:5000/health"
echo "   curl http://localhost:5001/health"
echo "   curl http://localhost:5002/health"
echo ""

# Guardar PIDs para referencia
echo "$REAL_PID" > ../../logs/real_server.pid
echo "$SYNTHETIC_PID" > ../../logs/synthetic_server.pid
echo "$QUALITY_PID" > ../../logs/quality_server.pid

echo "🎯 ¡TODOS LOS SERVIDORES LISTOS!"
echo ""
echo "💡 Recomendación: Usar el modelo CALIDAD DE RED (Puerto 5002)"
echo "   porque está basado en la lógica del dueño de la empresa" 