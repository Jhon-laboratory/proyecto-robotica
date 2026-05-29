#!/usr/bin/env python3
"""
CREADOR DE COLLAGE - Solo para combinar videos existentes
Toma los 9 videos de videos_individuales/ y crea un collage 3x3
"""

import os
import cv2
import numpy as np
from datetime import datetime
import glob

def encontrar_videos():
    """Busca los 9 videos en la carpeta videos_individuales"""
    
    print("🔍 Buscando videos en videos_individuales/...")
    
    # Patrones de búsqueda
    videos = []
    
    # Orden específico: [LP_D, LP_A, LP_R, SC_D, SC_A, SC_R, CB_D, CB_A, CB_R]
    orden = [
        ('La Paz', 'DIJKSTRA'),
        ('La Paz', 'A*'),
        ('La Paz', 'RRT'),
        ('Santa Cruz', 'DIJKSTRA'),
        ('Santa Cruz', 'A*'),
        ('Santa Cruz', 'RRT'),
        ('Cochabamba', 'DIJKSTRA'),
        ('Cochabamba', 'A*'),
        ('Cochabamba', 'RRT')
    ]
    
    # Buscar el video más reciente para cada combinación
    for ciudad, algoritmo in orden:
        patron = f"videos_individuales/{ciudad}_{algoritmo}_*.mp4"
        archivos = glob.glob(patron)
        if archivos:
            # Tomar el más reciente (por fecha en nombre)
            archivos.sort(reverse=True)
            videos.append(archivos[0])
            print(f"  ✓ Encontrado: {os.path.basename(archivos[0])}")
        else:
            print(f"  ❌ No encontrado: {ciudad} - {algoritmo}")
            return None
    
    return videos

def crear_collage_opencv(lista_videos, output="collage_final.mp4"):
    """Crea collage 3x3 usando OpenCV"""
    
    print("\n" + "="*60)
    print("🎨 Creando collage de videos 3x3...")
    print("="*60)
    
    if len(lista_videos) != 9:
        print(f"❌ Se necesitan 9 videos, pero hay {len(lista_videos)}")
        return None
    
    # Dimensiones esperadas (640x480)
    ancho = 640
    alto = 480
    
    # Crear carpeta de salida
    os.makedirs("videos_collage", exist_ok=True)
    output_path = f"videos_collage/{output}"
    
    # Abrir todos los videos
    caps = []
    for video in lista_videos:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print(f"❌ No se pudo abrir: {video}")
            return None
        caps.append(cap)
    
    # Obtener propiedades
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    frames_totales = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps)
    
    print(f"  📽️  FPS: {fps}")
    print(f"  📽️  Frames totales: {frames_totales}")
    print(f"  ⏱️  Duración: {frames_totales/fps:.2f}s")
    
    # Crear video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (ancho*3, alto*3))
    
    frames_procesados = 0
    
    for frame_num in range(frames_totales):
        # Leer frame de cada video
        frames = []
        valido = True
        
        for cap in caps:
            ret, frame = cap.read()
            if not ret:
                valido = False
                break
            # Redimensionar por si acaso
            if frame.shape[1] != ancho or frame.shape[0] != alto:
                frame = cv2.resize(frame, (ancho, alto))
            frames.append(frame)
        
        if not valido:
            break
        
        # Organizar en grid 3x3
        fila1 = np.hstack([frames[0], frames[1], frames[2]])
        fila2 = np.hstack([frames[3], frames[4], frames[5]])
        fila3 = np.hstack([frames[6], frames[7], frames[8]])
        
        collage = np.vstack([fila1, fila2, fila3])
        
        # Añadir títulos
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Títulos de columnas (algoritmos)
        cv2.putText(collage, "DIJKSTRA", (ancho//2 - 50, 40), font, 0.8, (255, 255, 255), 2)
        cv2.putText(collage, "A*", (ancho*3//2 - 30, 40), font, 0.8, (255, 255, 255), 2)
        cv2.putText(collage, "RRT", (ancho*5//2 - 30, 40), font, 0.8, (255, 255, 255), 2)
        
        # Títulos de filas (ciudades) - en el margen izquierdo
        cv2.putText(collage, "La Paz", (20, alto//2), font, 0.8, (255, 255, 255), 2)
        cv2.putText(collage, "Santa Cruz", (20, alto*3//2), font, 0.8, (255, 255, 255), 2)
        cv2.putText(collage, "Cochabamba", (20, alto*5//2), font, 0.8, (255, 255, 255), 2)
        
        # Añadir líneas divisorias
        # Líneas verticales
        cv2.line(collage, (ancho, 0), (ancho, alto*3), (100, 100, 100), 2)
        cv2.line(collage, (ancho*2, 0), (ancho*2, alto*3), (100, 100, 100), 2)
        # Líneas horizontales
        cv2.line(collage, (0, alto), (ancho*3, alto), (100, 100, 100), 2)
        cv2.line(collage, (0, alto*2), (ancho*3, alto*2), (100, 100, 100), 2)
        
        out.write(collage)
        frames_procesados += 1
        
        # Mostrar progreso
        if frames_procesados % 30 == 0:
            print(f"  ⏳ Progreso: {frames_procesados}/{frames_totales} frames ({frames_procesados/frames_totales*100:.1f}%)")
    
    # Liberar recursos
    for cap in caps:
        cap.release()
    out.release()
    
    print(f"\n✅ Collage guardado: {output_path}")
    print(f"  📊 Frames procesados: {frames_procesados}")
    print(f"  ⏱️  Duración final: {frames_procesados/fps:.2f}s")
    
    return output_path

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     CREADOR DE COLLAGE - SOLO COMBINAR VIDEOS               ║
    ║     Toma los 9 videos de videos_individuales/               ║
    ║     y crea un collage 3x3 en videos_collage/                ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Buscar videos
    videos = encontrar_videos()
    if not videos:
        print("\n❌ No se encontraron todos los videos necesarios.")
        print("   Asegúrate de tener en videos_individuales/:")
        print("   - La Paz_DIJKSTRA_*.mp4")
        print("   - La Paz_A*_*.mp4")
        print("   - La Paz_RRT_*.mp4")
        print("   - Santa Cruz_DIJKSTRA_*.mp4")
        print("   - Santa Cruz_A*_*.mp4")
        print("   - Santa Cruz_RRT_*.mp4")
        print("   - Cochabamba_DIJKSTRA_*.mp4")
        print("   - Cochabamba_A*_*.mp4")
        print("   - Cochabamba_RRT_*.mp4")
        return
    
    print("\n✅ Todos los videos encontrados!")
    
    # Preguntar nombre del archivo de salida
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_name = f"collage_3x3_{timestamp}.mp4"
    
    print(f"\n📁 Nombre del archivo de salida (Enter para '{default_name}'):")
    nombre = input("👉 ").strip()
    if not nombre:
        nombre = default_name
    if not nombre.endswith('.mp4'):
        nombre += '.mp4'
    
    # Crear collage
    crear_collage_opencv(videos, nombre)
    
    print("\n" + "="*60)
    print("✅ PROCESO COMPLETADO")
    print("="*60)
    print(f"📁 Collage guardado en: videos_collage/{nombre}")
    print("="*60)

if __name__ == "__main__":
    main()
