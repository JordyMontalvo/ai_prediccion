#!/usr/bin/env python3

print("=== PRUEBA PASO A PASO ===")

# Paso 1: Importar librerías
print("1. Importando librerías...")
try:
    import pandas as pd
    import numpy as np
    import json
    from datetime import datetime, timedelta
    from collections import defaultdict
    import warnings
    warnings.filterwarnings('ignore')
    print("✅ Librerías importadas correctamente")
except Exception as e:
    print(f"❌ Error importando librerías: {e}")
    exit(1)

# Paso 2: Crear datos de prueba
print("\n2. Creando datos de prueba...")
try:
    # Crear datos sintéticos
    sample_users = []
    for i in range(100):
        user = {
            'id': f'user_{i}',
            'name': f'Usuario {i}',
            'email': f'user{i}@example.com',
            'plan': 'basic' if i < 50 else 'pioneer',
            'affiliation_date': datetime.now() - timedelta(days=i*10),
            'points': i * 10,
            'affiliation_points': i * 5,
            'country': 'US' if i < 70 else 'MX'
        }
        sample_users.append(user)
    
    print(f"✅ {len(sample_users)} usuarios de prueba creados")
except Exception as e:
    print(f"❌ Error creando datos de prueba: {e}")
    exit(1)

# Paso 3: Crear DataFrame
print("\n3. Creando DataFrame...")
try:
    df = pd.DataFrame(sample_users)
    print(f"✅ DataFrame creado con {len(df)} filas y {len(df.columns)} columnas")
    print(f"Columnas: {list(df.columns)}")
except Exception as e:
    print(f"❌ Error creando DataFrame: {e}")
    exit(1)

# Paso 4: Calcular features básicos
print("\n4. Calculando features básicos...")
try:
    # Simular features de liderazgo
    df['days_since_affiliation'] = (datetime.now() - df['affiliation_date']).dt.days
    df['leadership_score'] = df['points'] + df['affiliation_points'] + df['days_since_affiliation']
    
    # Crear etiquetas de liderazgo
    df['leadership_label'] = pd.cut(
        df['leadership_score'], 
        bins=[-1, 100, 200, 1000], 
        labels=[0, 1, 2]
    )
    
    print("✅ Features calculados correctamente")
    print(f"Distribución de liderazgo: {df['leadership_label'].value_counts().to_dict()}")
except Exception as e:
    print(f"❌ Error calculando features: {e}")
    exit(1)

# Paso 5: Guardar archivo
print("\n5. Guardando archivo...")
try:
    filename = 'test_features.csv'
    df.to_csv(filename, index=False)
    print(f"✅ Archivo guardado como {filename}")
    
    # Verificar que se guardó
    import os
    if os.path.exists(filename):
        size = os.path.getsize(filename)
        print(f"✅ Archivo existe, tamaño: {size} bytes")
    else:
        print("❌ Archivo no se guardó correctamente")
        
except Exception as e:
    print(f"❌ Error guardando archivo: {e}")
    exit(1)

print("\n=== PRUEBA COMPLETADA EXITOSAMENTE ===")
print("El sistema Python está funcionando correctamente")
print("El problema debe estar en el script data_analyzer.py original") 