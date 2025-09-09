#!/bin/bash

# MLM Leadership Prediction - Setup Script
# Este script automatiza la instalación y configuración del proyecto

echo "=== MLM Leadership Prediction - Setup Script ==="
echo ""

# Verificar si Python 3 está instalado
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 no está instalado. Por favor, instala Python 3.8+ primero."
    exit 1
fi

echo "✅ Python 3 encontrado: $(python3 --version)"

# Verificar si pip está instalado
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 no está instalado. Por favor, instala pip3 primero."
    exit 1
fi

echo "✅ pip3 encontrado: $(pip3 --version)"

# Crear entorno virtual (opcional pero recomendado)
echo ""
echo "🔧 Creando entorno virtual..."
python3 -m venv venv

# Activar entorno virtual
echo "🔧 Activando entorno virtual..."
source venv/bin/activate

# Actualizar pip
echo "🔧 Actualizando pip..."
pip install --upgrade pip

# Instalar dependencias
echo ""
echo "📦 Instalando dependencias..."
pip install -r requirements.txt

# Verificar instalación
echo ""
echo "🔍 Verificando instalación..."
python3 -c "import pandas, numpy, sklearn, xgboost, lightgbm; print('✅ Todas las dependencias instaladas correctamente')"

# Crear directorio para datos
echo ""
echo "📁 Creando directorios..."
mkdir -p data
mkdir -p models
mkdir -p results

# Verificar MongoDB
echo ""
echo "🔍 Verificando MongoDB..."
if command -v mongod &> /dev/null; then
    echo "✅ MongoDB encontrado en el sistema"
    
    # Verificar si MongoDB está ejecutándose
    if pgrep -x "mongod" > /dev/null; then
        echo "✅ MongoDB está ejecutándose"
    else
        echo "⚠️  MongoDB no está ejecutándose. Por favor, inicia MongoDB antes de usar el sistema."
    fi
else
    echo "⚠️  MongoDB no está instalado. Por favor, instala MongoDB para usar datos reales."
fi

# Crear archivo de configuración
echo ""
echo "⚙️  Creando archivo de configuración..."
cat > config.py << EOF
# MLM Leadership Prediction - Configuration
# Configuración del sistema de predicción

# Configuración de MongoDB
MONGODB_CONFIG = {
    'host': 'localhost',
    'port': 27017,
    'database': 'sifrah',
    'username': None,  # Configurar si es necesario
    'password': None,  # Configurar si es necesario
    'auth_source': 'admin'
}

# Configuración del modelo
MODEL_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
    'scoring': 'f1_weighted'
}

# Configuración de features
FEATURE_CONFIG = {
    'min_network_size': 1,
    'min_transactions': 0,
    'min_affiliations': 0,
    'leadership_thresholds': {
        'low': 40,
        'medium': 70,
        'high': 100
    }
}

# Configuración de archivos
FILE_CONFIG = {
    'features_file': 'data/mlm_features.csv',
    'model_file': 'models/mlm_leadership_model.pkl',
    'results_dir': 'results/'
}
EOF

echo "✅ Archivo de configuración creado: config.py"

# Crear script de ejecución rápida
echo ""
echo "🚀 Creando script de ejecución rápida..."
cat > run_analysis.sh << 'EOF'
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
EOF

chmod +x run_analysis.sh
echo "✅ Script de ejecución rápida creado: run_analysis.sh"

# Crear script de monitoreo
echo ""
echo "📊 Creando script de monitoreo..."
cat > monitor_model.py << 'EOF'
#!/usr/bin/env python3
"""
Script de monitoreo del modelo MLM
Monitorea el rendimiento del modelo y genera reportes
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

def check_model_performance():
    """Verificar el rendimiento del modelo"""
    print("=== Monitoreo del Modelo MLM ===")
    
    # Verificar archivos del modelo
    model_files = [
        'models/mlm_leadership_model.pkl',
        'data/mlm_features.csv'
    ]
    
    for file_path in model_files:
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"✅ {file_path} - {file_size:.2f} MB")
        else:
            print(f"❌ {file_path} - No encontrado")
    
    # Verificar directorio de resultados
    if os.path.exists('results/'):
        result_files = os.listdir('results/')
        print(f"📁 Archivos de resultados: {len(result_files)}")
        for file in result_files:
            print(f"  - {file}")
    else:
        print("❌ Directorio de resultados no encontrado")

def generate_performance_report():
    """Generar reporte de rendimiento"""
    print("\n=== Generando Reporte de Rendimiento ===")
    
    # Crear directorio de resultados si no existe
    os.makedirs('results', exist_ok=True)
    
    # Generar reporte básico
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_status': 'Active' if os.path.exists('models/mlm_leadership_model.pkl') else 'Inactive',
        'data_status': 'Available' if os.path.exists('data/mlm_features.csv') else 'Unavailable',
        'last_update': datetime.now().strftime('%Y-%m-%d')
    }
    
    # Guardar reporte
    report_df = pd.DataFrame([report])
    report_df.to_csv('results/performance_report.csv', index=False)
    
    print("✅ Reporte de rendimiento generado: results/performance_report.csv")

if __name__ == "__main__":
    check_model_performance()
    generate_performance_report()
EOF

echo "✅ Script de monitoreo creado: monitor_model.py"

# Mostrar resumen de instalación
echo ""
echo "🎉 === INSTALACIÓN COMPLETADA ==="
echo ""
echo "📁 Estructura del proyecto:"
echo "  ├── data/                    # Directorio para datos"
echo "  ├── models/                  # Directorio para modelos"
echo "  ├── results/                 # Directorio para resultados"
echo "  ├── venv/                    # Entorno virtual Python"
echo "  ├── config.py                # Archivo de configuración"
echo "  ├── run_analysis.sh          # Script de ejecución rápida"
echo "  └── monitor_model.py         # Script de monitoreo"
echo ""
echo "🚀 Para comenzar:"
echo "  1. Activa el entorno virtual: source venv/bin/activate"
echo "  2. Ejecuta el análisis completo: ./run_analysis.sh"
echo "  3. O ejecuta scripts individuales:"
echo "     - python3 data_analyzer.py"
echo "     - python3 mlm_leadership_model.py"
echo "     - python3 demo_prediction.py"
echo ""
echo "📊 Para monitorear el modelo: python3 monitor_model.py"
echo ""
echo "⚠️  IMPORTANTE: Asegúrate de que MongoDB esté ejecutándose antes de usar datos reales."
echo ""
echo "✅ ¡El sistema está listo para usar!" 