# MLM Leadership Prediction Model

## Descripción del Proyecto

Este proyecto implementa un modelo de **Machine Learning** para predecir futuros líderes en empresas MLM (Multi-Level Marketing) basándose en datos históricos de comportamiento de usuarios.

## 🎯 Objetivo

Identificar usuarios con alto potencial de liderazgo en la empresa MLM para:
- **Focalizar recursos** de entrenamiento y desarrollo
- **Identificar tempranamente** a futuros líderes
- **Optimizar estrategias** de retención y crecimiento
- **Mejorar la rentabilidad** del negocio

## 📊 Variables Utilizadas

### Variables de Usuario
- **Plan actual** (basic, pioneer, master, diamond, crown)
- **Tiempo desde afiliación** (días)
- **Puntos totales** y puntos de afiliación
- **País/región** de operación

### Variables de Red
- **Nivel en la jerarquía** de la red
- **Número de hijos directos**
- **Tamaño total de la red** (descendientes)
- **Cobertura de red**

### Variables de Actividad
- **Compras recurrentes** (afiliaciones)
- **Frecuencia de transacciones**
- **Valor total de transacciones**
- **Número de activaciones**
- **Frecuencia de ingresos al sistema**

### Variables de Rendimiento
- **Volumen de recolecciones**
- **Métodos de pago utilizados**
- **Estado de aprobaciones**
- **Historial de bonificaciones**

## 🏗️ Arquitectura del Sistema

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   MongoDB DB    │    │  Data Analyzer  │    │  ML Model      │
│                 │    │                 │    │                 │
│ - users         │───▶│ - Feature       │───▶│ - Training     │
│ - affiliations  │    │   Extraction    │    │ - Evaluation   │
│ - transactions  │    │ - Data Cleaning │    │ - Prediction   │
│ - tree          │    │ - Label Creation│    │ - Deployment   │
│ - activations   │    │                 │    │                 │
│ - collects      │    └─────────────────┘    └─────────────────┘
└─────────────────┘
```

## 📁 Estructura del Proyecto

```
ml-prediction/
├── requirements.txt              # Dependencias Python
├── data_analyzer.py             # Analizador de datos y extracción de features
├── mlm_leadership_model.py      # Modelo de ML principal
├── mongodb_connector.py         # Conector a MongoDB
├── demo_prediction.py           # Script de demostración
├── README.md                    # Este archivo
└── mlm_features.csv            # Features extraídos (generado)
```

## 🚀 Instalación y Configuración

### 1. Instalar Dependencias

```bash
cd ml-prediction
pip install -r requirements.txt
```

### 2. Configurar MongoDB

Asegúrate de que MongoDB esté ejecutándose y accesible. El proyecto está configurado para conectarse a:
- **Host**: localhost
- **Puerto**: 27017
- **Base de datos**: sifrah

### 3. Verificar Datos

Asegúrate de que las siguientes colecciones existan en tu base de datos:
- `users` - Información de usuarios
- `affiliations` - Datos de afiliaciones
- `transactions` - Transacciones y bonificaciones
- `tree` - Estructura jerárquica de la red
- `activations` - Activaciones de productos
- `collects` - Recolecciones de usuarios

## 🔧 Uso del Sistema

### Paso 1: Análisis de Datos

```bash
python data_analyzer.py
```

Este script:
- Analiza la estructura de datos de MongoDB
- Extrae features relevantes para el modelo
- Crea etiquetas de liderazgo basadas en reglas de negocio
- Guarda los datos procesados en `mlm_features.csv`

### Paso 2: Entrenamiento del Modelo

```bash
python mlm_leadership_model.py
```

Este script:
- Carga los features extraídos
- Entrena múltiples algoritmos de ML
- Evalúa el rendimiento de cada modelo
- Selecciona el mejor modelo
- Realiza optimización de hiperparámetros
- Guarda el modelo entrenado

### Paso 3: Conexión Directa a MongoDB (Opcional)

```bash
python mongodb_connector.py
```

Este script:
- Se conecta directamente a tu base de datos MongoDB
- Extrae datos en tiempo real
- Los convierte a formato CSV para análisis

### Paso 4: Demostración del Modelo

```bash
python demo_prediction.py
```

Este script:
- Carga el modelo entrenado
- Crea usuarios de ejemplo
- Demuestra predicciones de liderazgo
- Proporciona análisis y recomendaciones

## 🤖 Algoritmos de Machine Learning

El sistema utiliza múltiples algoritmos para encontrar el mejor modelo:

### Algoritmos Implementados
1. **Random Forest** - Excelente para datos tabulares
2. **Gradient Boosting** - Alto rendimiento predictivo
3. **XGBoost** - Optimizado para velocidad y precisión
4. **LightGBM** - Eficiente en memoria y velocidad
5. **Logistic Regression** - Modelo interpretable
6. **Support Vector Machine** - Bueno para clasificación

### Selección del Mejor Modelo
El sistema evalúa automáticamente todos los modelos usando:
- **Accuracy** - Precisión general
- **F1-Score** - Balance entre precisión y recall
- **ROC AUC** - Capacidad discriminativa
- **Cross-validation** - Validación robusta

## 📈 Métricas de Evaluación

### Métricas de Clasificación
- **Precisión**: Exactitud de las predicciones positivas
- **Recall**: Capacidad de encontrar todos los líderes
- **F1-Score**: Media armónica de precisión y recall
- **ROC AUC**: Capacidad de distinguir entre clases

### Interpretación de Resultados
- **Alto F1-Score** (>0.8): Modelo confiable
- **F1-Score Medio** (0.6-0.8): Modelo aceptable
- **F1-Score Bajo** (<0.6): Necesita mejora

## 🎯 Interpretación de Predicciones

### Niveles de Liderazgo
- **Alto (High)**: Usuario con fuerte potencial de liderazgo
- **Medio (Medium)**: Usuario con potencial moderado
- **Bajo (Low)**: Usuario en etapas tempranas

### Factores Clave
1. **Tamaño de red** (≥20 personas = alto potencial)
2. **Actividad transaccional** (≥15 transacciones = alto potencial)
3. **Frecuencia de afiliaciones** (≥10 afiliaciones = alto potencial)
4. **Engagement general** (puntuación ≥500 = alto potencial)

## 🔄 Flujo de Trabajo Recomendado

### Para Producción
1. **Configurar pipeline automatizado** para extracción diaria de datos
2. **Reentrenar modelo mensualmente** con nuevos datos
3. **Monitorear rendimiento** del modelo continuamente
4. **Actualizar reglas de negocio** según sea necesario

### Para Desarrollo
1. **Experimentar con nuevas features** basadas en insights del negocio
2. **Probar diferentes algoritmos** y configuraciones
3. **Validar resultados** con expertos del dominio
4. **Iterar y mejorar** el modelo continuamente

## 📊 Visualizaciones y Reportes

El sistema genera automáticamente:
- **Comparación de modelos** (accuracy, F1-score)
- **Importancia de features** (top 10 variables)
- **Matriz de confusión** del mejor modelo
- **Gráficos de rendimiento** guardados como PNG

## 🚨 Consideraciones Importantes

### Limitaciones
- **Datos históricos**: El modelo necesita suficiente historia para ser efectivo
- **Cambios en el negocio**: Las reglas pueden cambiar, requiriendo reentrenamiento
- **Sesgo de datos**: Los datos históricos pueden reflejar sesgos existentes

### Mejores Prácticas
- **Validar predicciones** con expertos del dominio
- **No depender únicamente** del modelo para decisiones críticas
- **Revisar regularmente** la relevancia de las features
- **Documentar cambios** en el modelo y sus resultados

## 🔮 Próximos Pasos y Mejoras

### Funcionalidades Futuras
1. **API REST** para integración con sistemas existentes
2. **Dashboard web** para visualización en tiempo real
3. **Alertas automáticas** para usuarios con alto potencial
4. **Integración con CRM** para seguimiento de leads
5. **Modelo de series temporales** para predicciones dinámicas

### Mejoras Técnicas
1. **Deep Learning** para patrones más complejos
2. **Feature engineering automático** usando AutoML
3. **Ensemble methods** para mayor robustez
4. **Interpretabilidad del modelo** (SHAP, LIME)

## 📞 Soporte y Contacto

Para preguntas o soporte técnico:
- Revisar la documentación del código
- Verificar logs de error en la consola
- Asegurar que todas las dependencias estén instaladas
- Verificar conectividad con MongoDB

## 📝 Licencia

Este proyecto está diseñado para uso interno de la empresa MLM. Por favor, respetar la confidencialidad de los datos y modelos.

---

**Nota**: Este sistema de predicción es una herramienta de apoyo a la toma de decisiones. Las predicciones deben ser validadas por expertos del dominio antes de implementar acciones basadas en ellas. # ai_prediccion
