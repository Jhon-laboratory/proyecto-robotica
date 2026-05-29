#!/usr/bin/env python3
"""
SIMULADOR COMPLETO CON COLLAGE EN MOVIMIENTO - VERSIÓN CORREGIDA
Asegura que cada simulación genere frames a intervalos regulares
"""

import os
import random
import time
import numpy as np
import osmnx as ox
import heapq
import cv2
from threading import Thread, Lock
from queue import Queue
from datetime import datetime
import csv
import pandas as pd

# ============================================
# CONFIGURACIÓN GLOBAL
# ============================================
CIUDADES = {
    'La Paz': {
        'coords': (-16.5, -68.15),
        'archivo': 'data/la_paz.graphml',
        'color': (100, 100, 255)  # Azul para mapa base
    },
    'Santa Cruz': {
        'coords': (-17.78, -63.18),
        'archivo': 'data/santa_cruz.graphml',
        'color': (100, 255, 100)  # Verde para mapa base
    },
    'Cochabamba': {
        'coords': (-17.38, -66.15),
        'archivo': 'data/cochabamba.graphml',
        'color': (255, 100, 100)  # Rojo para mapa base
    }
}

ALGORITMOS = ['DIJKSTRA', 'A*', 'RRT']
COLORES_ALGORITMOS = {
    'DIJKSTRA': (50, 100, 255),   # Naranja para exploración
    'A*': (50, 255, 100),         # Verde para exploración
    'RRT': (255, 100, 50)         # Naranja-rojizo para exploración
}

class LockEscritura:
    def __init__(self):
        self.lock = Lock()
    
    def escribir(self, mensaje):
        with self.lock:
            print(mensaje)

logger = LockEscritura()

# ============================================
# REGISTRO DE SIMULACIONES
# ============================================
class RegistroSimulaciones:
    def __init__(self, archivo="registro_simulaciones_completo.csv"):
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
        self.lock = Lock()
    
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
        with self.lock:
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
            
            logger.escribir(f"📝 Registro: {ciudad} - {algoritmo} (ID:{self.simulacion_actual})")
            self.simulacion_actual += 1

# ============================================
# VISUALIZADOR MEJORADO
# ============================================
class VisualizadorMejorado:
    def __init__(self, G, ciudad, algoritmo, width=640, height=480):
        self.G = G
        self.ciudad = ciudad
        self.algoritmo = algoritmo
        self.width = width
        self.height = height
        self.color_exploracion = COLORES_ALGORITMOS[algoritmo]
        self.color_base = CIUDADES[ciudad]['color']
        
        # Calcular límites
        self.nodes = list(G.nodes(data=True))
        self.xs = [data['x'] for _, data in self.nodes]
        self.ys = [data['y'] for _, data in self.nodes]
        self.x_min, self.x_max = min(self.xs), max(self.xs)
        self.y_min, self.y_max = min(self.ys), max(self.ys)
        
        # Escala
        rango_x = self.x_max - self.x_min
        rango_y = self.y_max - self.y_min
        self.x_scale = width / rango_x
        self.y_scale = height / rango_y
        
        # Posiciones de nodos
        self.posiciones = {}
        for node, data in self.nodes:
            x = int((data['x'] - self.x_min) * self.x_scale)
            y = int((data['y'] - self.y_min) * self.y_scale)
            self.posiciones[node] = (x, y)
        
        # Mapa base (calles en color de ciudad)
        self.mapa_base = np.zeros((height, width, 3), dtype=np.uint8)
        for u, v, data in G.edges(data=True):
            if u in self.posiciones and v in self.posiciones:
                x1, y1 = self.posiciones[u]
                x2, y2 = self.posiciones[v]
                cv2.line(self.mapa_base, (x1, y1), (x2, y2), self.color_base, 1)
        
        # Variables para animación
        self.visitados_actual = set()
        self.frontera_actual = set()
        self.camino_actual = None
        self.origen = None
        self.destino = None
        self.camino_encontrado = False
    
    def actualizar(self, visitados, frontera, camino=None):
        self.visitados_actual = visitados
        self.frontera_actual = frontera
        if camino is not None:
            self.camino_actual = camino
            self.camino_encontrado = True
    
    def dibujar_frame(self, origen, destino, tiempo_actual):
        img = self.mapa_base.copy()
        
        # 1. Dibujar calles exploradas (color del algoritmo)
        lineas_dibujadas = set()
        for nodo in self.visitados_actual:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.visitados_actual and v in self.posiciones:
                        linea_id = tuple(sorted([nodo, v]))
                        if linea_id not in lineas_dibujadas:
                            lineas_dibujadas.add(linea_id)
                            x2, y2 = self.posiciones[v]
                            cv2.line(img, (x, y), (x2, y2), self.color_exploracion, 2)
        
        # 2. Dibujar frontera actual (amarillo neón)
        for nodo in self.frontera_actual:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.posiciones and (v in self.visitados_actual or v in self.frontera_actual):
                        x2, y2 = self.posiciones[v]
                        cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 3)
        
        # 3. Dibujar camino final (blanco brillante) - MÁS GRUESO
        if self.camino_actual and len(self.camino_actual) > 1:
            for i in range(len(self.camino_actual)-1):
                if self.camino_actual[i] in self.posiciones and self.camino_actual[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[self.camino_actual[i]]
                    x2, y2 = self.posiciones[self.camino_actual[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
        
        # 4. Origen y destino
        if origen and origen in self.posiciones:
            x, y = self.posiciones[origen]
            cv2.circle(img, (x, y), 12, (0, 255, 0), -1)
            cv2.circle(img, (x, y), 15, (255, 255, 255), 2)
            cv2.putText(img, "S", (x-8, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            cv2.circle(img, (x, y), 12, (0, 0, 255), -1)
            cv2.circle(img, (x, y), 15, (255, 255, 255), 2)
            cv2.putText(img, "E", (x-8, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        
        # 5. Información en pantalla
        info = f"{self.algoritmo} | Pasos: {len(self.visitados_actual)} | T: {tiempo_actual:.1f}s"
        if self.camino_encontrado:
            info += " | 🏁 DESTINO!"
        cv2.putText(img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        
        return img

# ============================================
# ALGORITMOS CON CAPTURA REGULAR DE FRAMES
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
        self.ultimo_frame_time = 0

class AlgoritmoDijkstra(AlgoritmoBase):
    def ejecutar(self):
        self.tiempo_inicio = time.time()
        dist = {self.origen: 0}
        prev = {self.origen: None}
        pq = [(0, self.origen)]
        frame_interval = 0.1  # 10 frames por segundo
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            # Enviar actualización a intervalos regulares
            ahora = time.time()
            if ahora - self.ultimo_frame_time >= frame_interval:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy(), self.camino))
                self.ultimo_frame_time = ahora
            
            if u == self.destino:
                # Reconstruir camino
                camino = []
                actual = u
                while actual is not None:
                    camino.append(actual)
                    actual = prev[actual]
                camino.reverse()
                self.camino = camino
                self.distancia = dist[self.destino]
                self.tiempo_total = time.time() - self.tiempo_inicio
                
                # Enviar frames finales con el camino
                for _ in range(5):  # 5 frames extras para mostrar el camino
                    self.cola_estado.put(('camino', self.visitados.copy(), self.frontera.copy(), self.camino))
                    time.sleep(frame_interval)
                
                self.finalizado = True
                return
            
            # Explorar vecinos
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
        frame_interval = 0.1
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            ahora = time.time()
            if ahora - self.ultimo_frame_time >= frame_interval:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy(), self.camino))
                self.ultimo_frame_time = ahora
            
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
                
                for _ in range(5):
                    self.cola_estado.put(('camino', self.visitados.copy(), self.frontera.copy(), self.camino))
                    time.sleep(frame_interval)
                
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
        frame_interval = 0.1
        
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
                
                ahora = time.time()
                if ahora - self.ultimo_frame_time >= frame_interval:
                    # Para RRT, convertimos el árbol a visitados
                    self.cola_estado.put(('update_rrt', self.arbol.copy(), self.nodos_rrt.copy(), self.camino))
                    self.ultimo_frame_time = ahora
                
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
                    
                    for _ in range(5):
                        self.cola_estado.put(('camino_rrt', self.arbol.copy(), self.nodos_rrt.copy(), self.camino))
                        time.sleep(frame_interval)
                    
                    self.finalizado = True
                    return
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

# ============================================
# SIMULADOR INDIVIDUAL CON CAPTURA DE FRAMES
# ============================================
def ejecutar_simulacion(ciudad, algoritmo, velocidad, resultados_dict, idx):
    """Ejecuta una simulación y captura frames a intervalos regulares"""
    
    # Cargar mapa
    archivo = CIUDADES[ciudad]['archivo']
    if os.path.exists(archivo):
        G = ox.load_graphml(archivo)
    else:
        G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo)
    
    # Elegir puntos aleatorios (consistentes)
    nodos = list(G.nodes)
    random.seed(hash(f"{ciudad}_{algoritmo}_{idx}") % 2**32)
    origen = random.choice(nodos)
    destino = random.choice(nodos)
    while destino == origen and len(nodos) > 1:
        destino = random.choice(nodos)
    
    logger.escribir(f"  🎯 {ciudad}-{algoritmo}: {origen} → {destino}")
    
    # Crear visualizador
    vis = VisualizadorMejorado(G, ciudad, algoritmo)
    
    # Crear algoritmo
    if algoritmo == 'DIJKSTRA':
        alg = AlgoritmoDijkstra(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    elif algoritmo == 'A*':
        alg = AlgoritmoAStar(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    else:
        alg = AlgoritmoRRT(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    
    # Iniciar hilo
    thread = Thread(target=alg.ejecutar)
    thread.daemon = True
    thread.start()
    
    # Capturar frames
    frames = []
    tiempos = []
    inicio = time.time()
    fps_deseado = 10
    intervalo_frame = 1.0 / fps_deseado
    ultimo_frame_time = 0
    
    while not alg.finalizado or not alg.cola_estado.empty():
        # Procesar mensajes de la cola
        while not alg.cola_estado.empty():
            msg = alg.cola_estado.get()
            tiempo_actual = time.time() - inicio
            
            if msg[0] == 'update':
                visitados, frontera, _, camino = msg[1], msg[2], msg[3], alg.camino
                vis.actualizar(visitados, frontera, camino)
                
            elif msg[0] == 'camino':
                visitados, frontera, camino = msg[1], msg[2], msg[3]
                vis.actualizar(visitados, frontera, camino)
                
            elif msg[0] == 'update_rrt':
                arbol, nodos_rrt, _ = msg[1], msg[2], msg[3]
                # Para RRT, convertir árbol a visitados
                visitados = set(nodos_rrt)
                vis.actualizar(visitados, set(), alg.camino)
            
            elif msg[0] == 'camino_rrt':
                arbol, nodos_rrt, camino = msg[1], msg[2], msg[3]
                visitados = set(nodos_rrt)
                vis.actualizar(visitados, set(), camino)
        
        # Capturar frame a intervalos regulares
        ahora = time.time() - inicio
        if ahora - ultimo_frame_time >= intervalo_frame:
            frame = vis.dibujar_frame(origen, destino, ahora)
            frames.append(frame)
            tiempos.append(ahora)
            ultimo_frame_time = ahora
        
        time.sleep(0.001)  # Pequeña pausa para no saturar CPU
    
    # Asegurar que tenemos al menos algunos frames
    if len(frames) < 10:
        # Completar con el último frame
        ultimo_frame = vis.dibujar_frame(origen, destino, alg.tiempo_total)
        while len(frames) < 10:
            frames.append(ultimo_frame)
            tiempos.append(alg.tiempo_total)
    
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
    
    logger.escribir(f"  ✅ {ciudad}-{algoritmo}: {len(frames)} frames, {alg.tiempo_total:.2f}s")
    
    resultados_dict[(ciudad, algoritmo)] = {
        'frames': frames,
        'tiempos': tiempos,
        'duracion': alg.tiempo_total,
        'origen': origen,
        'destino': destino,
        'exito': exito
    }

# ============================================
# CREADOR DE COLLAGE CON MOVIMIENTO
# ============================================
def crear_collage_sincronizado(resultados, output="collage_final.mp4"):
    """Crea un collage 3x3 con movimiento sincronizado"""
    
    print("\n" + "="*60)
    print("🎨 Creando collage sincronizado 3x3...")
    print("="*60)
    
    # Orden de las simulaciones
    orden = [
        ('La Paz', 'DIJKSTRA'), ('La Paz', 'A*'), ('La Paz', 'RRT'),
        ('Santa Cruz', 'DIJKSTRA'), ('Santa Cruz', 'A*'), ('Santa Cruz', 'RRT'),
        ('Cochabamba', 'DIJKSTRA'), ('Cochabamba', 'A*'), ('Cochabamba', 'RRT')
    ]
    
    # Verificar que tenemos todos
    for ciudad, algoritmo in orden:
        if (ciudad, algoritmo) not in resultados:
            print(f"❌ Falta: {ciudad} - {algoritmo}")
            return None
    
    # Encontrar el número mínimo de frames
    num_frames = min(len(resultados[(c,a)]['frames']) for c,a in orden)
    print(f"📽️  Frames por simulación: {num_frames}")
    print(f"⏱️  Duración aproximada: {num_frames/10:.2f}s")
    
    # Dimensiones de cada video
    alto, ancho = 480, 640
    
    # Crear video writer
    os.makedirs("videos_collage", exist_ok=True)
    output_path = f"videos_collage/{output}"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 10, (ancho*3, alto*3))
    
    # Crear collage frame por frame
    for frame_idx in range(num_frames):
        # Recopilar frames de esta posición
        frames_fila = []
        for key in orden:
            frames_fila.append(resultados[key]['frames'][frame_idx])
        
        # Organizar en grid
        fila1 = np.hstack(frames_fila[0:3])
        fila2 = np.hstack(frames_fila[3:6])
        fila3 = np.hstack(frames_fila[6:9])
        
        collage = np.vstack([fila1, fila2, fila3])
        
        # Añadir títulos y líneas divisorias
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # Títulos de columnas (algoritmos) - FONDO NEGRO PARA MEJOR VISIBILIDAD
        cv2.rectangle(collage, (ancho//2 - 80, 10), (ancho//2 + 80, 45), (0, 0, 0), -1)
        cv2.putText(collage, "DIJKSTRA", (ancho//2 - 70, 35), font, 0.8, (255, 255, 255), 2)
        
        cv2.rectangle(collage, (ancho*3//2 - 50, 10), (ancho*3//2 + 50, 45), (0, 0, 0), -1)
        cv2.putText(collage, "A*", (ancho*3//2 - 30, 35), font, 0.8, (255, 255, 255), 2)
        
        cv2.rectangle(collage, (ancho*5//2 - 50, 10), (ancho*5//2 + 50, 45), (0, 0, 0), -1)
        cv2.putText(collage, "RRT", (ancho*5//2 - 30, 35), font, 0.8, (255, 255, 255), 2)
        
        # Títulos de filas (ciudades)
        cv2.rectangle(collage, (10, alto//2 - 20), (120, alto//2 + 10), (0, 0, 0), -1)
        cv2.putText(collage, "La Paz", (20, alto//2), font, 0.8, (255, 255, 255), 2)
        
        cv2.rectangle(collage, (10, alto*3//2 - 20), (150, alto*3//2 + 10), (0, 0, 0), -1)
        cv2.putText(collage, "Santa Cruz", (20, alto*3//2), font, 0.8, (255, 255, 255), 2)
        
        cv2.rectangle(collage, (10, alto*5//2 - 20), (170, alto*5//2 + 10), (0, 0, 0), -1)
        cv2.putText(collage, "Cochabamba", (20, alto*5//2), font, 0.8, (255, 255, 255), 2)
        
        # Líneas divisorias
        cv2.line(collage, (ancho, 0), (ancho, alto*3), (100, 100, 100), 2)
        cv2.line(collage, (ancho*2, 0), (ancho*2, alto*3), (100, 100, 100), 2)
        cv2.line(collage, (0, alto), (ancho*3, alto), (100, 100, 100), 2)
        cv2.line(collage, (0, alto*2), (ancho*3, alto*2), (100, 100, 100), 2)
        
        # Marca de tiempo
        tiempo_actual = frame_idx / 10
        cv2.rectangle(collage, (10, alto*3-40), (200, alto*3-15), (0, 0, 0), -1)
        cv2.putText(collage, f"T: {tiempo_actual:.1f}s", (20, alto*3-20), font, 0.7, (200, 200, 200), 2)
        
        out.write(collage)
        
        if (frame_idx + 1) % 30 == 0:
            print(f"  ⏳ Progreso: {frame_idx+1}/{num_frames} frames ({(frame_idx+1)/num_frames*100:.1f}%)")
    
    out.release()
    print(f"\n✅ Collage guardado: {output_path}")
    print(f"  📊 Frames totales: {num_frames}")
    print(f"  ⏱️  Duración final: {num_frames/10:.2f}s")
    
    return output_path

# ============================================
# SIMULADOR PRINCIPAL
# ============================================
def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     SIMULADOR COMPLETO CON COLLAGE EN MOVIMIENTO            ║
    ║     9 simulaciones → 1 video collage 3x3 sincronizado      ║
    ║     CON CAMINO BLANCO AL FINALIZAR                          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Crear carpetas
    os.makedirs("data", exist_ok=True)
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
    
    # Orden de ejecución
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
    
    # Ejecutar simulaciones una por una
    resultados = {}
    
    for i, (ciudad, algoritmo) in enumerate(orden, 1):
        print(f"\n{'#'*60}")
        print(f"# SIMULACIÓN {i}/9: {ciudad} - {algoritmo}")
        print(f"{'#'*60}")
        
        ejecutar_simulacion(ciudad, algoritmo, velocidad, resultados, i)
    
    # Crear collage
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_collage = f"collage_3x3_{timestamp}.mp4"
    collage_path = crear_collage_sincronizado(resultados, nombre_collage)
    
    # Resumen final
    print("\n" + "="*60)
    print("✅ PROCESO COMPLETADO")
    print("="*60)
    print(f"📁 Collage final: {collage_path}")
    print(f"📊 Registro: registro_simulaciones_completo.csv")
    print("="*60)
    
    # Mostrar qué simulaciones tuvieron éxito
    print("\n📈 RESULTADOS DE LAS SIMULACIONES:")
    for (ciudad, algoritmo), data in resultados.items():
        estado = "✅" if data['exito'] else "❌"
        print(f"  {estado} {ciudad} - {algoritmo}: {data['duracion']:.2f}s, {len(data['frames'])} frames")

if __name__ == "__main__":
    main()

