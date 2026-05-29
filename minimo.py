#!/usr/bin/env python3
print("INICIANDO PROGRAMA MÍNIMO")

import sys
import os

print(f"Directorio actual: {os.getcwd()}")
print(f"Python path: {sys.path}")

# Intentar crear las carpetas
os.makedirs('data', exist_ok=True)
os.makedirs('frames/dijkstra', exist_ok=True)
os.makedirs('frames/astar', exist_ok=True)
os.makedirs('mapas_calor', exist_ok=True)

print("Carpetas creadas")

# Intentar importar osmnx
try:
    import osmnx as ox
    print("✅ OSMnx importado")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("Instalando...")
    os.system('pip install osmnx')
    import osmnx as ox
    print("✅ Instalado e importado")

print("PROGRAMA FINALIZADO")
