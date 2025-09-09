#!/bin/bash

# Script para iniciar ambos servidores MLM API
# Modelo Real (Puerto 5000) y Modelo Sintético (Puerto 5001)

echo "🚀 Iniciando ambos servidores MLM API..."
echo ""

# Función para verificar si un puerto está en uso
check_port() {
    if lsof -Pi :$1 -sTCP:LISTEN -t >/dev/null ; then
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

echo ""
echo "📊 Configuración de servidores:"
echo "   🟢 Modelo REAL (Datos MongoDB) - Puerto 5000"
echo "   🟡 Modelo SINTÉTICO (Datos generados) - Puerto 5001"
echo ""

# Iniciar servidor del modelo real en segundo plano
echo "🟢 Iniciando servidor del modelo REAL (Puerto 5000)..."
cd /home/saywite/Documents/sifrah/ml-prediction/scripts/deployment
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
sleep 3

echo ""
echo "✅ Servidores iniciados correctamente!"
echo ""
echo "🔗 Endpoints disponibles:"
echo "   🟢 Modelo REAL:"
echo "      - Health: http://localhost:5000/health"
echo "      - Predict: http://localhost:5000/predict"
echo "      - Compare: http://localhost:5000/compare"
echo ""
echo "   🟡 Modelo SINTÉTICO:"
echo "      - Health: http://localhost:5001/health"
echo "      - Predict: http://localhost:5001/predict"
echo "      - Compare: http://localhost:5001/compare"
echo ""
echo "📝 Logs:"
echo "   - Real: logs/real_server.log"
echo "   - Synthetic: logs/synthetic_server.log"
echo ""
echo "🛑 Para detener los servidores:"
echo "   kill $REAL_PID $SYNTHETIC_PID"
echo ""
echo "🔍 Para verificar estado:"
echo "   curl http://localhost:5000/health"
echo "   curl http://localhost:5001/health"
echo ""

# Guardar PIDs para referencia
echo "$REAL_PID" > ../../logs/real_server.pid
echo "$SYNTHETIC_PID" > ../../logs/synthetic_server.pid

echo "🎯 Servidores listos para usar!" 