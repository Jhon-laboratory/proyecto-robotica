#!/usr/bin/env python3
"""
SIMULADOR CON COLLAGE FINAL - VERSIÓN CORREGIDA
Ejecuta 9 simulaciones una por una y las combina en un video
3 Ciudades × 3 Algoritmos = 9 videos individuales + 1 video collage
"""

import os
import random
import time
import numpy as np
import osmnx as ox
import heapq
import cv2
from threading import Thread
from queue import Queue
from datetime import datetime
import csv
import pandas as pd

# Intentar importar moviepy de diferentes maneras
try:
    # Versión nueva
    from moviepy import VideoFileClip, clips_array, vfx
    from moviepy.video.VideoClip import TextClip
    from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
    print("✅ MoviePy importado (versión nueva)")
except ImportError:
    try:
        # Versión antigua
        from moviepy.editor import VideoFileClip, clips_array, vfx, TextClip, CompositeVideoClip
        print("✅ MoviePy importado (versión antigua)")
    except ImportError:
        print("❌ Error: No se pudo importar MoviePy")
        print("📦 Instalando moviepy correctamente...")
        os.system('pip install moviepy')
        try:
            from moviepy import VideoFileClip, clips_array, vfx
            from moviepy.video.VideoClip import TextClip
            from moviepy.video.compositing.CompositeVideoClip import CompositeVideoClip
            print("✅ MoviePy instalado e importado")
        except:
            print("❌ Error persistente con MoviePy")
            exit(1)

# ============================================
# CONFIGURACIÓN GLOBAL
# ============================================
CIUDADES = {
    'La Paz': {
        'coords': (-16.5, -68.15),
        'archivo': 'data/la_paz.graphml',
        'color': (255, 100, 100)  # Rojo suave
    },
    'Santa Cruz': {
        'coords': (-17.78, -63.18),
        'archivo': 'data/santa_cruz.graphml',
        'color': (100, 255, 100)  # Verde suave
    },
    'Cochabamba': {
        'coords': (-17.38, -66.15),
        'archivo': 'data/cochabamba.graphml',
        'color': (100, 100, 255)  # Azul suave
    }
}

ALGORITMOS = ['DIJKSTRA', 'A*', 'RRT']
COLORES_ALGORITMOS = {
    'DIJKSTRA': (50, 100, 255),   # Naranja
    'A*': (50, 255, 100),         # Verde
    'RRT': (255, 100, 50)         # Naranja-rojizo
}

# ============================================
# CLASE PARA REGISTRO DE SIMULACIONES
# ============================================
class RegistroSimulaciones:
    def __init__(self, archivo="registro_simulaciones_collage.csv"):
        self.archivo = archivo
        self.campos = [
            'simulacion_id',
            'timestamp',
            'ciudad',
            'algoritmo',
            'origen_nodo',
            'destino_nodo',
            'exito',
            'tiempo_segundos',
            'iteraciones_pasos',
            'distancia_metros',
            'distancia_km',
            'nodos_visitados',
            'longitud_camino_nodos'
        ]
        self.crear_si_no_existe()
        self.simulacion_actual = 0
        self.cargar_ultimo_id()
    
    def crear_si_no_existe(self):
        if not os.path.exists(self.archivo):
            with open(self.archivo, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(self.campos)
            print(f"📊 Archivo de registro creado: {self.archivo}")
    
    def cargar_ultimo_id(self):
        try:
            if os.path.exists(self.archivo):
                df = pd.read_csv(self.archivo)
                if not df.empty:
                    self.simulacion_actual = df['simulacion_id'].max() + 1
                else:
                    self.simulacion_actual = 1
            else:
                self.simulacion_actual = 1
        except:
            self.simulacion_actual = 1
    
    def guardar_resultado(self, ciudad, algoritmo, origen, destino, exito, 
                          tiempo, iteraciones, distancia, visitados, camino):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        distancia_km = distancia / 1000 if distancia != float('inf') else 0
        longitud_camino = len(camino) if camino else 0
        
        fila = [
            self.simulacion_actual,
            timestamp,
            ciudad,
            algoritmo,
            origen,
            destino,
            exito,
            round(tiempo, 3),
            iteraciones,
            round(distancia, 1) if distancia != float('inf') else -1,
            round(distancia_km, 2),
            visitados,
            longitud_camino
        ]
        
        with open(self.archivo, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(fila)
        
        print(f"📝 Registro: {ciudad} - {algoritmo} (ID:{self.simulacion_actual})")
        self.simulacion_actual += 1

# ============================================
# VISUALIZADOR PARA CADA SIMULACIÓN
# ============================================
class VisualizadorSimulacion:
    def __init__(self, G, ciudad, algoritmo, width=640, height=480):
        self.G = G
        self.ciudad = ciudad
        self.algoritmo = algoritmo
        self.width = width
        self.height = height
        self.color = COLORES_ALGORITMOS[algoritmo]
        color_ciudad = CIUDADES[ciudad]['color']
        
        # Calcular posiciones de nodos
        self.nodes = list(G.nodes(data=True))
        self.xs = [data['x'] for _, data in self.nodes]
        self.ys = [data['y'] for _, data in self.nodes]
        self.x_min, self.x_max = min(self.xs), max(self.xs)
        self.y_min, self.y_max = min(self.ys), max(self.ys)
        
        self.x_scale = width / (self.x_max - self.x_min)
        self.y_scale = height / (self.y_max - self.y_min)
        
        self.posiciones = {}
        for node, data in self.nodes:
            x = int((data['x'] - self.x_min) * self.x_scale)
            y = int((data['y'] - self.y_min) * self.y_scale)
            self.posiciones[node] = (x, y)
        
        # Crear mapa base
        self.mapa_base = np.zeros((height, width, 3), dtype=np.uint8)
        for u, v, data in G.edges(data=True):
            if u in self.posiciones and v in self.posiciones:
                x1, y1 = self.posiciones[u]
                x2, y2 = self.posiciones[v]
                # Usar color de ciudad para el mapa base
                cv2.line(self.mapa_base, (x1, y1), (x2, y2), color_ciudad, 1)
    
    def dibujar_estado(self, visitados, frontera, camino=None, origen=None, destino=None):
        img = self.mapa_base.copy()
        
        # Calles exploradas
        lineas_dibujadas = set()
        for nodo in visitados:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in visitados and v in self.posiciones:
                        linea_id = tuple(sorted([nodo, v]))
                        if linea_id not in lineas_dibujadas:
                            lineas_dibujadas.add(linea_id)
                            x2, y2 = self.posiciones[v]
                            cv2.line(img, (x, y), (x2, y2), self.color, 2)
        
        # Frontera (exploración actual)
        for nodo in frontera:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.posiciones and (v in visitados or v in frontera):
                        x2, y2 = self.posiciones[v]
                        cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 3)
        
        # Camino final
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 4)
        
        # Origen y destino
        if origen and origen in self.posiciones:
            x, y = self.posiciones[origen]
            cv2.circle(img, (x, y), 10, (0, 255, 0), -1)
            cv2.putText(img, "S", (x-5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            cv2.circle(img, (x, y), 10, (0, 0, 255), -1)
            cv2.putText(img, "E", (x-5, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        return img

# ============================================
# ALGORITMOS
# ============================================
class AlgoritmoBase:
    def __init__(self, G, visualizador, origen, destino, nombre, ciudad, velocidad=0.02):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.nombre = nombre
        self.ciudad = ciudad
        self.velocidad = velocidad
        
        self.visitados = set()
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.distancia = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.activo = True
        self.cola_estado = Queue()
        self.nodos_visitados_count = 0
        self.finalizado = False

class AlgoritmoDijkstra(AlgoritmoBase):
    def ejecutar(self):
        self.tiempo_inicio = time.time()
        dist = {self.origen: 0}
        prev = {self.origen: None}
        pq = [(0, self.origen)]
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            if self.pasos % 10 == 0:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
                time.sleep(self.velocidad)
            
            if u == self.destino:
                camino = []
                actual = u
                while actual is not None:
                    camino.append(actual)
                    actual = prev[actual]
                camino.reverse()
                self.camino = camino
                self.distancia = dist[self.destino]
                self.tiempo_total = time.time() - self.tiempo_inicio
                self.cola_estado.put(('camino', self.camino))
                self.finalizado = True
                return
            
            for v in self.G.neighbors(u):
                if v in self.visitados:
                    continue
                
                peso = 1
                try:
                    peso = self.G.edges[u, v, 0].get('length', 1)
                except:
                    pass
                
                nueva_dist = d + peso
                
                if v not in dist or nueva_dist < dist[v]:
                    dist[v] = nueva_dist
                    prev[v] = u
                    heapq.heappush(pq, (nueva_dist, v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

class AlgoritmoAStar(AlgoritmoBase):
    def heuristica(self, u, v):
        x1, y1 = self.G.nodes[u]['x'], self.G.nodes[u]['y']
        x2, y2 = self.G.nodes[v]['x'], self.G.nodes[v]['y']
        return ((x2 - x1)**2 + (y2 - y1)**2)**0.5 * 111000
    
    def ejecutar(self):
        self.tiempo_inicio = time.time()
        g_score = {self.origen: 0}
        f_score = {self.origen: self.heuristica(self.origen, self.destino)}
        prev = {self.origen: None}
        pq = [(f_score[self.origen], self.origen)]
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            if self.pasos % 10 == 0:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
                time.sleep(self.velocidad)
            
            if u == self.destino:
                camino = []
                actual = u
                while actual is not None:
                    camino.append(actual)
                    actual = prev[actual]
                camino.reverse()
                self.camino = camino
                self.distancia = g_score[self.destino]
                self.tiempo_total = time.time() - self.tiempo_inicio
                self.cola_estado.put(('camino', self.camino))
                self.finalizado = True
                return
            
            for v in self.G.neighbors(u):
                if v in self.visitados:
                    continue
                
                peso = 1
                try:
                    peso = self.G.edges[u, v, 0].get('length', 1)
                except:
                    pass
                
                nuevo_g = g_score[u] + peso
                
                if v not in g_score or nuevo_g < g_score[v]:
                    g_score[v] = nuevo_g
                    f_score[v] = nuevo_g + self.heuristica(v, self.destino)
                    prev[v] = u
                    heapq.heappush(pq, (f_score[v], v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

class AlgoritmoRRT(AlgoritmoBase):
    def __init__(self, G, visualizador, origen, destino, nombre, ciudad, velocidad=0.02):
        super().__init__(G, visualizador, origen, destino, nombre, ciudad, velocidad)
        self.arbol = {origen: None}
        self.nodos_rrt = [origen]
        self.max_iteraciones = 3000
        self.goal_bias = 0.15
        self.step_size = 40
    
    def sample_random_node(self):
        if random.random() < self.goal_bias:
            return self.destino
        return random.choice(list(self.G.nodes))
    
    def nearest_node(self, target):
        if target not in self.vis.posiciones:
            return self.origen
        tx, ty = self.vis.posiciones[target]
        min_dist = float('inf')
        nearest = self.origen
        for node in self.nodos_rrt:
            if node in self.vis.posiciones:
                nx, ny = self.vis.posiciones[node]
                dist = (nx - tx)**2 + (ny - ty)**2
                if dist < min_dist:
                    min_dist = dist
                    nearest = node
        return nearest
    
    def steer(self, from_node, to_node):
        if from_node not in self.vis.posiciones or to_node not in self.vis.posiciones:
            return from_node
        fx, fy = self.vis.posiciones[from_node]
        tx, ty = self.vis.posiciones[to_node]
        dx, dy = tx - fx, ty - fy
        dist = np.sqrt(dx*dx + dy*dy)
        if dist < self.step_size:
            return to_node
        ratio = self.step_size / dist
        new_x = int(fx + dx * ratio)
        new_y = int(fy + dy * ratio)
        min_dist = float('inf')
        best_node = from_node
        for node, (nx, ny) in self.vis.posiciones.items():
            d = (nx - new_x)**2 + (ny - new_y)**2
            if d < min_dist:
                min_dist = d
                best_node = node
        return best_node
    
    def ejecutar(self):
        self.tiempo_inicio = time.time()
        
        for i in range(self.max_iteraciones):
            if not self.activo or self.finalizado:
                break
            
            self.pasos = i + 1
            q_rand = self.sample_random_node()
            q_near = self.nearest_node(q_rand)
            q_new = self.steer(q_near, q_rand)
            
            if q_new != q_near and q_new not in self.arbol:
                self.arbol[q_new] = q_near
                self.nodos_rrt.append(q_new)
                self.visitados.add(q_new)
                self.nodos_visitados_count = len(self.nodos_rrt)
                
                if i % 20 == 0:
                    # Para RRT, necesitamos enviar el árbol
                    # Creamos un mensaje especial
                    self.cola_estado.put(('update_rrt', self.arbol.copy(), self.nodos_rrt.copy()))
                    time.sleep(self.velocidad)
                
                if q_new == self.destino or self.steer(q_new, self.destino) == self.destino:
                    if q_new != self.destino:
                        self.arbol[self.destino] = q_new
                        self.nodos_rrt.append(self.destino)
                    
                    camino = []
                    actual = self.destino
                    while actual is not None:
                        camino.append(actual)
                        actual = self.arbol.get(actual)
                    camino.reverse()
                    self.camino = camino
                    self.tiempo_total = time.time() - self.tiempo_inicio
                    self.cola_estado.put(('camino', self.camino))
                    self.finalizado = True
                    return
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

# ============================================
# GRABADOR DE VIDEO INDIVIDUAL
# ============================================
class GrabadorVideoIndividual:
    def __init__(self):
        self.carpeta_videos = "videos_individuales"
        os.makedirs(self.carpeta_videos, exist_ok=True)
        self.carpeta_collage = "videos_collage"
        os.makedirs(self.carpeta_collage, exist_ok=True)
    
    def grabar_simulacion(self, ciudad, algoritmo, velocidad=0.02):
        """Graba una simulación individual y guarda el video"""
        
        print(f"\n{'='*60}")
        print(f"🎬 Grabando: {ciudad} - {algoritmo}")
        print(f"{'='*60}")
        
        # Cargar mapa
        archivo = CIUDADES[ciudad]['archivo']
        if os.path.exists(archivo):
            G = ox.load_graphml(archivo)
        else:
            G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
            G = ox.convert.to_undirected(G)
            ox.save_graphml(G, archivo)
        
        # Elegir puntos aleatorios (fijos para esta simulación)
        nodos = list(G.nodes)
        random.seed(hash(f"{ciudad}_{algoritmo}") % 2**32)  # Seed determinístico
        origen = random.choice(nodos)
        destino = random.choice(nodos)
        while destino == origen and len(nodos) > 1:
            destino = random.choice(nodos)
        
        print(f"📍 Origen: {origen} | Destino: {destino}")
        
        # Crear visualizador
        vis = VisualizadorSimulacion(G, ciudad, algoritmo)
        
        # Crear algoritmo
        if algoritmo == 'DIJKSTRA':
            alg = AlgoritmoDijkstra(G, vis, origen, destino, algoritmo, ciudad, velocidad)
        elif algoritmo == 'A*':
            alg = AlgoritmoAStar(G, vis, origen, destino, algoritmo, ciudad, velocidad)
        else:  # RRT
            alg = AlgoritmoRRT(G, vis, origen, destino, algoritmo, ciudad, velocidad)
        
        # Iniciar hilo
        thread = Thread(target=alg.ejecutar)
        thread.daemon = True
        thread.start()
        
        # Preparar grabación
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre_archivo = f"{self.carpeta_videos}/{ciudad}_{algoritmo}_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(nombre_archivo, fourcc, 10, (640, 480))
        
        frames_grabados = 0
        tiempo_inicio = time.time()
        ultimo_frame = None
        
        try:
            while not alg.finalizado:
                if not alg.cola_estado.empty():
                    msg = alg.cola_estado.get()
                    
                    if msg[0] == 'update':
                        ultimo_frame = vis.dibujar_estado(msg[1], msg[2], alg.camino, origen, destino)
                    elif msg[0] == 'update_rrt':
                        # Para RRT, dibujar el árbol
                        if hasattr(alg, 'arbol'):
                            ultimo_frame = vis.mapa_base.copy()
                            for hijo, padre in msg[1].items():
                                if padre and hijo in vis.posiciones and padre in vis.posiciones:
                                    x1, y1 = vis.posiciones[hijo]
                                    x2, y2 = vis.posiciones[padre]
                                    cv2.line(ultimo_frame, (x1, y1), (x2, y2), vis.color, 2)
                    elif msg[0] == 'camino':
                        ultimo_frame = vis.dibujar_estado(alg.visitados, alg.frontera, msg[1], origen, destino)
                    
                    if ultimo_frame is not None:
                        # Añadir información
                        t = time.time() - tiempo_inicio
                        info = f"{ciudad} - {algoritmo} | Pasos: {alg.pasos} | Tiempo: {t:.1f}s"
                        cv2.putText(ultimo_frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                        
                        # Guardar frame
                        out.write(ultimo_frame)
                        frames_grabados += 1
                        
                        # Mostrar progreso en terminal
                        if frames_grabados % 30 == 0:
                            print(f"  ⏳ Progreso: {alg.pasos} pasos, {t:.1f}s")
                
                time.sleep(0.01)
            
            # Esperar a que termine el hilo
            thread.join(timeout=1)
            
        finally:
            out.release()
            print(f"✅ Video guardado: {nombre_archivo} ({frames_grabados} frames)")
        
        # Guardar resultados
        registro = RegistroSimulaciones()
        exito = alg.camino is not None
        registro.guardar_resultado(
            ciudad, algoritmo, origen, destino, exito,
            alg.tiempo_total, alg.pasos, 
            alg.distancia if exito else 0,
            alg.nodos_visitados_count,
            alg.camino
        )
        
        return nombre_archivo

# ============================================
# CREADOR DE COLLAGE
# ============================================
def crear_collage_videos(lista_videos, output="collage_final.mp4"):
    """Crea un collage 3x3 con los 9 videos"""
    
    print("\n" + "="*60)
    print("🎨 Creando collage de videos 3x3...")
    print("="*60)
    
    if len(lista_videos) != 9:
        print(f"❌ Se necesitan 9 videos, pero hay {len(lista_videos)}")
        return
    
    try:
        # Cargar todos los videos
        clips = []
        for video in lista_videos:
            if os.path.exists(video):
                clip = VideoFileClip(video)
                # Ajustar duración para que todos tengan la misma
                clips.append(clip)
                print(f"  ✓ Cargado: {os.path.basename(video)}")
            else:
                print(f"  ❌ No encontrado: {video}")
                return
        
        # Encontrar la duración mínima
        duracion_min = min(clip.duration for clip in clips)
        print(f"  ⏱️  Duración común: {duracion_min:.2f}s")
        
        # Recortar todos a la misma duración
        clips_ajustados = [clip.subclip(0, duracion_min) for clip in clips]
        
        # Organizar en grid 3x3
        # Orden: [LP_D, LP_A, LP_R, SC_D, SC_A, SC_R, CB_D, CB_A, CB_R]
        grid = [
            [clips_ajustados[0], clips_ajustados[1], clips_ajustados[2]],
            [clips_ajustados[3], clips_ajustados[4], clips_ajustados[5]],
            [clips_ajustados[6], clips_ajustados[7], clips_ajustados[8]]
        ]
        
        # Crear collage
        final_clip = clips_array(grid)
        
        # Guardar
        output_path = f"videos_collage/{output}"
        final_clip.write_videofile(output_path, codec='libx264', fps=10)
        
        print(f"✅ Collage guardado: {output_path}")
        
        # Cerrar clips
        for clip in clips:
            clip.close()
        
        return output_path
        
    except Exception as e:
        print(f"❌ Error creando collage: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================
# SIMULADOR PRINCIPAL
# ============================================
def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     SIMULADOR CON COLLAGE FINAL                             ║
    ║     3 Ciudades × 3 Algoritmos = 9 videos + 1 collage       ║
    ║     La Paz | Santa Cruz | Cochabamba                        ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Crear carpetas
    os.makedirs("data", exist_ok=True)
    os.makedirs("videos_individuales", exist_ok=True)
    os.makedirs("videos_collage", exist_ok=True)
    
    # Verificar mapas
    print("🔍 Verificando mapas de ciudades...")
    for ciudad, datos in CIUDADES.items():
        if not os.path.exists(datos['archivo']):
            print(f"📥 Descargando mapa de {ciudad}...")
            G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
            G = ox.convert.to_undirected(G)
            ox.save_graphml(G, datos['archivo'])
            print(f"✅ {ciudad} listo")
    
    # Configurar velocidad
    print("\n⚡ Velocidad de simulación:")
    print("1. Lenta (0.05s) - Para apreciar detalles")
    print("2. Normal (0.02s)")
    print("3. Rápida (0.01s)")
    
    opcion = input("👉 Opción: ").strip()
    velocidades = {'1': 0.05, '2': 0.02, '3': 0.01}
    velocidad = velocidades.get(opcion, 0.02)
    
    # Ejecutar las 9 simulaciones una por una
    grabador = GrabadorVideoIndividual()
    videos_generados = []
    
    orden_simulaciones = [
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
    
    for i, (ciudad, algoritmo) in enumerate(orden_simulaciones, 1):
        print(f"\n{'#'*60}")
        print(f"# SIMULACIÓN {i}/9: {ciudad} - {algoritmo}")
        print(f"{'#'*60}")
        
        video_path = grabador.grabar_simulacion(ciudad, algoritmo, velocidad)
        videos_generados.append(video_path)
    
    # Crear collage
    print("\n" + "="*60)
    print("🎯 CREANDO COLLAGE FINAL")
    print("="*60)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    collage_path = crear_collage_videos(videos_generados, f"collage_3x3_{timestamp}.mp4")
    
    # Resumen final
    print("\n" + "="*60)
    print("✅ PROCESO COMPLETADO")
    print("="*60)
    print(f"📁 Videos individuales: videos_individuales/ (9 videos)")
    print(f"📁 Collage final: videos_collage/ (1 video)")
    print(f"📊 Registro: registro_simulaciones_collage.csv")
    print("="*60)

if __name__ == "__main__":
    main()
