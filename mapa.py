#!/usr/bin/env python3
"""
Visualizador de mapas REALES de Bolivia
Muestra el mapa satelital y la superposición del grafo
"""

import os
import osmnx as ox
import matplotlib.pyplot as plt
import folium
from folium import plugins
import webbrowser

def ver_mapa_real_la_paz():
    """Muestra el mapa REAL de La Paz con superposición del grafo"""
    
    print("=" * 60)
    print("🗺️  MAPA REAL DE LA PAZ, BOLIVIA")
    print("=" * 60)
    
    # Cargar el grafo
    archivo_mapa = "data/la_paz.graphml"
    if os.path.exists(archivo_mapa):
        print("📂 Cargando grafo guardado...")
        G = ox.load_graphml(archivo_mapa)
    else:
        print("🌍 Descargando datos de La Paz...")
        G = ox.graph_from_place("La Paz, Bolivia", network_type="drive")
        ox.save_graphml(G, archivo_mapa)
    
    print(f"✅ Datos cargados: {len(G.nodes):,} nodos")
    
    # ============================================
    # MAPA 1: SATÉLITE (Google Satellite)
    # ============================================
    print("\n🛰️  Generando mapa satelital...")
    
    # Crear mapa centrado en La Paz
    mapa1 = folium.Map(
        location=[-16.5, -68.15], 
        zoom_start=12,
        tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
        attr='Google Satellite'
    )
    
    # Añadir calles del grafo en amarillo neón
    for u, v, data in G.edges(data=True):
        if 'geometry' in data:
            points = [(lat, lon) for lon, lat in data['geometry'].coords]
            folium.PolyLine(
                points, 
                color='#FFD700',  # Amarillo oro
                weight=3,
                opacity=0.8,
                popup=f"Calle: {data.get('name', 'Sin nombre')}"
            ).add_to(mapa1)
        else:
            u_lat = G.nodes[u]['y']
            u_lon = G.nodes[u]['x']
            v_lat = G.nodes[v]['y']
            v_lon = G.nodes[v]['x']
            folium.PolyLine(
                [(u_lat, u_lon), (v_lat, v_lon)], 
                color='#FFD700',
                weight=3,
                opacity=0.8
            ).add_to(mapa1)
    
    # Añadir control de capas
    folium.LayerControl().add_to(mapa1)
    
    # Guardar mapa satelital
    mapa1.save('mapa_la_paz_satelital.html')
    print("✅ Mapa satelital guardado: mapa_la_paz_satelital.html")
    
    # ============================================
    # MAPA 2: CALLEJERO (OpenStreetMap)
    # ============================================
    print("\n🏙️  Generando mapa callejero...")
    
    mapa2 = folium.Map(
        location=[-16.5, -68.15], 
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Añadir calles del grafo en rojo
    for u, v, data in G.edges(data=True):
        if 'geometry' in data:
            points = [(lat, lon) for lon, lat in data['geometry'].coords]
            folium.PolyLine(
                points, 
                color='#FF4444',  # Rojo brillante
                weight=2,
                opacity=0.7,
                popup=f"Calle: {data.get('name', 'Sin nombre')}"
            ).add_to(mapa2)
        else:
            u_lat = G.nodes[u]['y']
            u_lon = G.nodes[u]['x']
            v_lat = G.nodes[v]['y']
            v_lon = G.nodes[v]['x']
            folium.PolyLine(
                [(u_lat, u_lon), (v_lat, v_lon)], 
                color='#FF4444',
                weight=2,
                opacity=0.7
            ).add_to(mapa2)
    
    mapa2.save('mapa_la_paz_callejero.html')
    print("✅ Mapa callejero guardado: mapa_la_paz_callejero.html")
    
    # ============================================
    # MAPA 3: HÍBRIDO (Satélite + Calles)
    # ============================================
    print("\n🔄 Generando mapa híbrido (satélite + calles)...")
    
    mapa3 = folium.Map(
        location=[-16.5, -68.15], 
        zoom_start=12,
        tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
        attr='Google Hybrid'
    )
    
    # Añadir calles con colores según tipo
    for u, v, data in G.edges(data=True):
        # Determinar color según tipo de calle
        highway = data.get('highway', 'unknown')
        if highway in ['motorway', 'trunk']:
            color = '#00FF00'  # Verde para autopistas
            weight = 4
        elif highway in ['primary', 'secondary']:
            color = '#FFFF00'  # Amarillo para vías principales
            weight = 3
        else:
            color = '#FF8800'  # Naranja para calles normales
            weight = 2
        
        if 'geometry' in data:
            points = [(lat, lon) for lon, lat in data['geometry'].coords]
            folium.PolyLine(
                points, 
                color=color,
                weight=weight,
                opacity=0.9,
                popup=f"{data.get('name', 'Sin nombre')} ({highway})"
            ).add_to(mapa3)
        else:
            u_lat = G.nodes[u]['y']
            u_lon = G.nodes[u]['x']
            v_lat = G.nodes[v]['y']
            v_lon = G.nodes[v]['x']
            folium.PolyLine(
                [(u_lat, u_lon), (v_lat, v_lon)], 
                color=color,
                weight=weight,
                opacity=0.9
            ).add_to(mapa3)
    
    # Añadir marcadores de lugares importantes
    lugares = {
        'Plaza Murillo': [-16.4958, -68.1336],
        'Mirador Killi Killi': [-16.4942, -68.1358],
        'Estación Central': [-16.4972, -68.1372],
        'Cementerio General': [-16.5053, -68.1361],
        'Sopocachi': [-16.5111, -68.1245],
        'Obrajes': [-16.5309, -68.1094],
        'Calacoto': [-16.5389, -68.0704]
    }
    
    for nombre, coords in lugares.items():
        folium.Marker(
            coords,
            popup=nombre,
            icon=folium.Icon(color='red', icon='info-sign')
        ).add_to(mapa3)
    
    mapa3.save('mapa_la_paz_hibrido.html')
    print("✅ Mapa híbrido guardado: mapa_la_paz_hibrido.html")
    
    # ============================================
    # MOSTRAR EN NAVEGADOR
    # ============================================
    print("\n" + "=" * 60)
    print("📂 Archivos generados:")
    print("   1. mapa_la_paz_satelital.html  - Vista satélite + calles amarillas")
    print("   2. mapa_la_paz_callejero.html   - Vista callejero + calles rojas")
    print("   3. mapa_la_paz_hibrido.html     - Vista híbrida + colores por tipo")
    print("=" * 60)
    
    # Preguntar cuál abrir
    print("\n🌐 ¿Qué mapa quieres abrir en el navegador?")
    print("1. Satelital")
    print("2. Callejero")
    print("3. Híbrido")
    print("4. Todos")
    print("5. Ninguno")
    
    opcion = input("👉 Opción: ").strip()
    
    if opcion == "1":
        webbrowser.open('mapa_la_paz_satelital.html')
    elif opcion == "2":
        webbrowser.open('mapa_la_paz_callejero.html')
    elif opcion == "3":
        webbrowser.open('mapa_la_paz_hibrido.html')
    elif opcion == "4":
        webbrowser.open('mapa_la_paz_satelital.html')
        webbrowser.open('mapa_la_paz_callejero.html')
        webbrowser.open('mapa_la_paz_hibrido.html')

def ver_santa_cruz():
    """Versión para Santa Cruz"""
    
    print("=" * 60)
    print("🗺️  MAPA REAL DE SANTA CRUZ, BOLIVIA")
    print("=" * 60)
    
    archivo_mapa = "data/santa_cruz.graphml"
    if os.path.exists(archivo_mapa):
        G = ox.load_graphml(archivo_mapa)
    else:
        G = ox.graph_from_place("Santa Cruz, Bolivia", network_type="drive")
        ox.save_graphml(G, archivo_mapa)
    
    # Crear mapa satelital
    mapa = folium.Map(
        location=[-17.78, -63.18], 
        zoom_start=12,
        tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
        attr='Google Satellite'
    )
    
    # Añadir calles
    for u, v, data in G.edges(data=True):
        if 'geometry' in data:
            points = [(lat, lon) for lon, lat in data['geometry'].coords]
            folium.PolyLine(points, color='#FFD700', weight=2, opacity=0.7).add_to(mapa)
    
    mapa.save('mapa_santa_cruz_satelital.html')
    print("✅ Mapa guardado: mapa_santa_cruz_satelital.html")
    webbrowser.open('mapa_santa_cruz_satelital.html')

def ver_cochabamba():
    """Versión para Cochabamba"""
    
    print("=" * 60)
    print("🗺️  MAPA REAL DE COCHABAMBA, BOLIVIA")
    print("=" * 60)
    
    archivo_mapa = "data/cochabamba.graphml"
    if os.path.exists(archivo_mapa):
        G = ox.load_graphml(archivo_mapa)
    else:
        G = ox.graph_from_place("Cochabamba, Bolivia", network_type="drive")
        ox.save_graphml(G, archivo_mapa)
    
    # Crear mapa satelital
    mapa = folium.Map(
        location=[-17.38, -66.15], 
        zoom_start=12,
        tiles='https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
        attr='Google Satellite'
    )
    
    # Añadir calles
    for u, v, data in G.edges(data=True):
        if 'geometry' in data:
            points = [(lat, lon) for lon, lat in data['geometry'].coords]
            folium.PolyLine(points, color='#FFD700', weight=2, opacity=0.7).add_to(mapa)
    
    mapa.save('mapa_cochabamba_satelital.html')
    print("✅ Mapa guardado: mapa_cochabamba_satelital.html")
    webbrowser.open('mapa_cochabamba_satelital.html')

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     VISUALIZADOR DE MAPAS REALES DE BOLIVIA                 ║
    ║     Satélite | Callejero | Híbrido                          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    os.makedirs("data", exist_ok=True)
    
    while True:
        print("\n" + "="*50)
        print("1. 🏔️  La Paz (con 3 tipos de mapa)")
        print("2. 🌴 Santa Cruz")
        print("3. ⛰️  Cochabamba")
        print("4. 🚪 Salir")
        print("="*50)
        
        opcion = input("👉 Opción: ").strip()
        
        if opcion == "1":
            ver_mapa_real_la_paz()
        elif opcion == "2":
            ver_santa_cruz()
        elif opcion == "3":
            ver_cochabamba()
        elif opcion == "4":
            print("\n👋 ¡Hasta luego!")
            break
        else:
            print("❌ Opción no válida")

if __name__ == "__main__":
    main()
