#!/usr/bin/env python3
"""
MEGA SIMULADOR - 9 Simulaciones en Paralelo (SIN VENTANAS)
3 Ciudades × 3 Algoritmos = 9 ejecuciones simultáneas
Solo graba videos y guarda datos - SIN INTERFAZ GRÁFICA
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
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing

# Configuración
os.environ['QT_QPA_PLATFORM'] = 'offscreen'  # Modo sin ventanas

# ============================================
# CONFIGURACIÓN GLOBAL
# ============================================
CIUDADES = {
    'La Paz': {
        'coords': (-16.5, -68.15),
        'archivo': 'data/la_paz.graphml',
        'nombre_archivo': 'la_paz'
    },
    'Santa Cruz': {
        'coords': (-17.78, -63.18),
        'archivo': 'data/santa_cruz.graphml',
        'nombre_archivo': 'santa_cruz'
    },
    'Cochabamba': {
        'coords': (-17.38, -66.15),
        'archivo': 'data/cochabamba.graphml',
        'nombre_archivo': 'cochabamba'
    }
}

ALGORITMOS = ['DIJKSTRA', 'A*', 'RRT']
COLORES_ALGORITMOS = {
    'DIJKSTRA': (50, 100, 255),  # Naranja
    'A*': (50, 255, 100),        # Verde
    'RRT': (255, 100, 50)         # Azul-naranja
}

class LockEscritura:
    """Para evitar que múltiples hilos escriban al mismo tiempo"""
    def __init__(self):
        self.lock = Lock()
    
    def escribir(self, mensaje):
        with self.lock:
            print(mensaje)

logger = LockEscritura()

# ============================================
# GRABADOR DE VIDEO (SIN VENTANAS)
# ============================================
class GrabadorVideo:
    def __init__(self, nombre_base="simulacion"):
        self.carpeta_videos = "videos_mega_sin_ventanas"
        os.makedirs(self.carpeta_videos, exist_ok=True)
        self.nombre_base = nombre_base
        self.grabando = False
        self.video_writer = None
        self.frame_count = 0
        self.fps = 10
        self.resolucion = (640, 480)  # Resolución más pequeña para rendimiento
        
    def iniciar_grabacion(self, simulacion_id, ciudad, algoritmo):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.carpeta_videos}/{ciudad}_{algoritmo}_{simulacion_id}_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(filename, fourcc, self.fps, self.resolucion)
        self.grabando = True
        self.frame_count = 0
        logger.escribir(f"🎥 Grabando: {filename}")
        return filename
    
    def agregar_frame(self, frame):
        if self.grabando and self.video_writer is not None:
            if frame.shape[1] != self.resolucion[0] or frame.shape[0] != self.resolucion[1]:
                frame = cv2.resize(frame, self.resolucion)
            self.video_writer.write(frame)
            self.frame_count += 1
    
    def detener_grabacion(self):
        if self.video_writer is not None:
            self.video_writer.release()
            logger.escribir(f"✅ Video guardado: {self.frame_count} frames")
            self.grabando = False
            self.video_writer = None

# ============================================
# REGISTRO DE SIMULACIONES
# ============================================
class RegistroSimulaciones:
    def __init__(self, archivo="registro_mega_simulaciones.csv"):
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
            'velocidad_pasos_seg',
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
            velocidad = iteraciones / tiempo if tiempo > 0 else 0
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
                round(velocidad, 1),
                visitados,
                longitud_camino
            ]
            
            with open(self.archivo, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(fila)
            
            logger.escribir(f"📝 Registro: {ciudad} - {algoritmo} (ID:{self.simulacion_actual})")
    
    def incrementar_simulacion(self):
        with self.lock:
            self.simulacion_actual += 1
            return self.simulacion_actual

# ============================================
# VISUALIZADOR SIN VENTANAS
# ============================================
class VisualizadorSinVentanas:
    def __init__(self, G, ciudad, algoritmo, width=640, height=480):
        self.G = G
        self.ciudad = ciudad
        self.algoritmo = algoritmo
        self.width = width
        self.height = height
        self.color = COLORES_ALGORITMOS[algoritmo]
        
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
                cv2.line(self.mapa_base, (x1, y1), (x2, y2), (40, 40, 40), 1)
        
        # Buffer para frames
        self.frame_buffer = []
    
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
        
        # Frontera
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
            cv2.circle(img, (x, y), 8, (0, 255, 0), -1)
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            cv2.circle(img, (x, y), 8, (0, 0, 255), -1)
        
        return img

# ============================================
# ALGORITMOS OPTIMIZADOS
# ============================================
class AlgoritmoBase:
    def __init__(self, G, visualizador, origen, destino, nombre, ciudad, velocidad=0.005):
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
        ultimo_frame = time.time()
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            # Actualizar cada 50 pasos o cada 0.5 segundos
            ahora = time.time()
            if self.pasos % 50 == 0 or ahora - ultimo_frame > 0.5:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
                ultimo_frame = ahora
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
        ultimo_frame = time.time()
        
        while pq and self.activo and not self.finalizado:
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            if self.pasos % 50 == 0 or time.time() - ultimo_frame > 0.5:
                self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
                ultimo_frame = time.time()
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
    def __init__(self, G, visualizador, origen, destino, nombre, ciudad, velocidad=0.005):
        super().__init__(G, visualizador, origen, destino, nombre, ciudad, velocidad)
        self.arbol = {origen: None}
        self.nodos_rrt = [origen]
        self.max_iteraciones = 2000
        self.goal_bias = 0.15
        self.step_size = 30
    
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
        ultimo_frame = time.time()
        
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
                
                if i % 50 == 0 or time.time() - ultimo_frame > 0.5:
                    self.cola_estado.put(('update_rrt', self.arbol.copy(), self.nodos_rrt.copy()))
                    ultimo_frame = time.time()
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
# SIMULADOR INDIVIDUAL (SIN VENTANAS)
# ============================================
def ejecutar_simulacion(ciudad, algoritmo, velocidad=0.005):
    """Ejecuta una simulación individual sin ventanas"""
    
    # Cargar grafo de la ciudad
    archivo = CIUDADES[ciudad]['archivo']
    if os.path.exists(archivo):
        G = ox.load_graphml(archivo)
    else:
        G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo)
    
    # Elegir origen y destino aleatorios
    nodos = list(G.nodes)
    origen = random.choice(nodos)
    destino = random.choice(nodos)
    while destino == origen and len(nodos) > 1:
        destino = random.choice(nodos)
    
    # Crear visualizador
    vis = VisualizadorSinVentanas(G, ciudad, algoritmo)
    
    # Crear algoritmo
    if algoritmo == 'DIJKSTRA':
        alg = AlgoritmoDijkstra(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    elif algoritmo == 'A*':
        alg = AlgoritmoAStar(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    else:  # RRT
        alg = AlgoritmoRRT(G, vis, origen, destino, algoritmo, ciudad, velocidad)
    
    # Iniciar hilo del algoritmo
    thread = Thread(target=alg.ejecutar)
    thread.daemon = True
    thread.start()
    
    # Iniciar grabación
    registro = RegistroSimulaciones()
    grabador = GrabadorVideo()
    grabador.iniciar_grabacion(registro.simulacion_actual, ciudad, algoritmo)
    
    ultima_img = None
    
    try:
        while not alg.finalizado:
            if not alg.cola_estado.empty():
                msg = alg.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img = vis.dibujar_estado(msg[1], msg[2], alg.camino, origen, destino)
                elif msg[0] == 'update_rrt':
                    if hasattr(alg, 'arbol'):
                        ultima_img = vis.mapa_base.copy()
                        for hijo, padre in msg[1].items():
                            if padre and hijo in vis.posiciones and padre in vis.posiciones:
                                x1, y1 = vis.posiciones[hijo]
                                x2, y2 = vis.posiciones[padre]
                                cv2.line(ultima_img, (x1, y1), (x2, y2), vis.color, 2)
                elif msg[0] == 'camino':
                    ultima_img = vis.dibujar_estado(alg.visitados, alg.frontera, msg[1], origen, destino)
                
                if ultima_img is not None:
                    t = time.time() - alg.tiempo_inicio
                    info = f"{ciudad[:3]}-{algoritmo[:3]} P:{alg.pasos} T:{t:.1f}s"
                    cv2.putText(ultima_img, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                    grabador.agregar_frame(ultima_img)
            
            time.sleep(0.01)
    
    finally:
        grabador.detener_grabacion()
        
        # Guardar resultados
        exito = alg.camino is not None
        registro.guardar_resultado(
            ciudad, algoritmo, origen, destino, exito,
            alg.tiempo_total, alg.pasos, 
            alg.distancia if exito else 0,
            alg.nodos_visitados_count,
            alg.camino
        )
        
        logger.escribir(f"✅ {ciudad} - {algoritmo} completado en {alg.tiempo_total:.2f}s")
    
    return {
        'ciudad': ciudad,
        'algoritmo': algoritmo,
        'tiempo': alg.tiempo_total,
        'exito': exito,
        'pasos': alg.pasos
    }

# ============================================
# SIMULADOR PRINCIPAL
# ============================================
def mega_simulacion(velocidad=0.005):
    """Ejecuta 9 simulaciones en paralelo sin ventanas"""
    
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     MEGA SIMULADOR - 9 SIMULACIONES EN PARALELO             ║
    ║     SIN VENTANAS - Solo videos y datos                      ║
    ║     3 Ciudades × 3 Algoritmos = 9 ejecuciones               ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    print(f"🚀 Iniciando 9 simulaciones simultáneas...")
    print(f"🐢 Velocidad: {velocidad*1000:.0f}ms por paso")
    print(f"💻 Usando {multiprocessing.cpu_count()} núcleos disponibles")
    print("=" * 60)
    
    # Crear todas las combinaciones
    combinaciones = []
    for ciudad in CIUDADES.keys():
        for algoritmo in ALGORITMOS:
            combinaciones.append((ciudad, algoritmo))
    
    # Ejecutar en paralelo con ThreadPoolExecutor
    resultados = []
    with ThreadPoolExecutor(max_workers=9) as executor:
        futures = []
        for ciudad, algoritmo in combinaciones:
            future = executor.submit(ejecutar_simulacion, ciudad, algoritmo, velocidad)
            futures.append(future)
        
        # Esperar a que todas terminen
        for i, future in enumerate(as_completed(futures), 1):
            try:
                resultado = future.result()
                resultados.append(resultado)
                print(f"📊 [{i}/9] {resultado['ciudad']} - {resultado['algoritmo']}: {resultado['tiempo']:.2f}s")
            except Exception as e:
                print(f"❌ Error en simulación: {e}")
    
    # Mostrar resumen final
    print("\n" + "=" * 60)
    print("📊 RESUMEN DE LAS 9 SIMULACIONES")
    print("=" * 60)
    
    for ciudad in CIUDADES.keys():
        print(f"\n🏙️  {ciudad}:")
        for alg in ALGORITMOS:
            res = next((r for r in resultados if r['ciudad'] == ciudad and r['algoritmo'] == alg), None)
            if res:
                estado = "✅" if res['exito'] else "❌"
                print(f"  {estado} {alg}: {res['tiempo']:.2f}s - {res['pasos']} pasos")
    
    print("\n" + "=" * 60)
    print("✅ TODAS LAS SIMULACIONES COMPLETADAS")
    print("📁 Videos guardados en: videos_mega_sin_ventanas/")
    print("📊 Datos guardados en: registro_mega_simulaciones.csv")
    print("=" * 60)

def main():
    os.makedirs("data", exist_ok=True)
    
    # Verificar/Descargar mapas primero (secuencial)
    print("🔍 Verificando mapas de ciudades...")
    for ciudad, datos in CIUDADES.items():
        if not os.path.exists(datos['archivo']):
            print(f"📥 Descargando mapa de {ciudad}...")
            G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
            G = ox.convert.to_undirected(G)
            ox.save_graphml(G, datos['archivo'])
            print(f"✅ {ciudad} listo")
    
    # Velocidad fija (rápida)
    mega_simulacion(velocidad=0.005)

if __name__ == "__main__":
    main()
