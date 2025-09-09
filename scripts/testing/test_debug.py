#!/usr/bin/env python3

print("=== SCRIPT DE PRUEBA ===")
print("Python está funcionando correctamente")

# Importar las librerías necesarias
try:
    import pandas as pd
    print("✅ pandas importado correctamente")
except ImportError as e:
    print(f"❌ Error importando pandas: {e}")

try:
    import numpy as np
    print("✅ numpy importado correctamente")
except ImportError as e:
    print(f"❌ Error importando numpy: {e}")

try:
    import json
    print("✅ json importado correctamente")
except ImportError as e:
    print(f"❌ Error importando json: {e}")

print("=== FIN DEL SCRIPT ===") 