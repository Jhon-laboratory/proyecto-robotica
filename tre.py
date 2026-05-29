#!/usr/bin/env python3
"""
Comparación de algoritmos: Dijkstra vs A* vs RRT
VERSIÓN COLLAGE 3x3 - Simula las tres ciudades en una sola ventana
La Paz, Cochabamba, Santa Cruz - Bolivia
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
import matplotlib.pyplot as plt

# Configurar estilo oscuro
plt.style.use('dark_background')

# Configurar OSMnx
ox.settings.use_cache = True
ox.settings.log_console = False

class VisualizadorCollage:
    """Clase que crea un collage 3x3 con las tres ciudades y tres algoritmos"""
    
    def __init__(self, grafos_ciudades, width=1920, height=1080):
        self.grafos = grafos_ciudades
        self.width = width
        self.height = height
        self.cell_width = width // 3
        self.cell_height = height // 3
        
        self.visualizadores = {}
        
        for ciudad, G in grafos_ciudades.items():
            self.visualizadores[ciudad] = self._crear_visualizador_ciudad(G, ciudad)
    
    def _crear_visualizador_ciudad(self, G, ciudad):
        """Crea un visualizador individual para una ciudad"""
        nodes = list(G.nodes(data=True))
        xs = [data['x'] for _, data in nodes]
        ys = [data['y'] for _, data in nodes]
        
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        x_scale = self.cell_width / (x_max - x_min) * 0.85
        y_scale = self.cell_height / (y_max - y_min) * 0.85
        
        posiciones = {}
        for node, data in nodes:
            x = int((data['x'] - x_min) * x_scale) + 30
            y = int((data['y'] - y_min) * y_scale) + 30
            posiciones[node] = (x, y)
        
        aristas_por_tipo = {
            'autopista': [], 'principal': [], 'normal': [], 'residencial': []
        }
        
        for u, v, data in G.edges(data=True):
            if u in posiciones and v in posiciones:
                arista = (posiciones[u], posiciones[v])
                tipo = data.get('highway', 'unknown')
                if isinstance(tipo, list):
                    tipo = tipo[0] if tipo else 'unknown'
                
                if tipo in ['motorway', 'motorway_link', 'trunk', 'trunk_link']:
                    aristas_por_tipo['autopista'].append(arista)
                elif tipo in ['primary', 'primary_link', 'secondary', 'secondary_link']:
                    aristas_por_tipo['principal'].append(arista)
                elif tipo in ['tertiary', 'tertiary_link']:
                    aristas_por_tipo['normal'].append(arista)
                else:
                    aristas_por_tipo['residencial'].append(arista)
        
        img_base = np.zeros((self.cell_height, self.cell_width, 3), dtype=np.uint8)
        
        for (x1, y1), (x2, y2) in aristas_por_tipo['residencial']:
            cv2.line(img_base, (x1, y1), (x2, y2), (40, 40, 40), 1)
        for (x1, y1), (x2, y2) in aristas_por_tipo['normal']:
            cv2.line(img_base, (x1, y1), (x2, y2), (60, 60, 60), 1)
        for (x1, y1), (x2, y2) in aristas_por_tipo['principal']:
            cv2.line(img_base, (x1, y1), (x2, y2), (80, 80, 80), 2)
        for (x1, y1), (x2, y2) in aristas_por_tipo['autopista']:
            cv2.line(img_base, (x1, y1), (x2, y2), (120, 120, 120), 2)
        
        return {
            'G': G,
            'posiciones': posiciones,
            'img_base': img_base,
            'ciudad': ciudad
        }
    
    def dibujar_algoritmo(self, ciudad, algoritmo, visitados, frontera, camino, origen, destino):
        vis = self.visualizadores[ciudad]
        img = vis['img_base'].copy()
        pos = vis['posiciones']
        G = vis['G']
        
        if algoritmo == 'DIJKSTRA':
            color_exploracion = (50, 100, 255)
        elif algoritmo == 'A*':
            color_exploracion = (50, 255, 100)
        else:
            color_exploracion = (255, 100, 50)
        
        lineas_dibujadas = set()
        for nodo in visitados:
            if nodo in pos:
                x, y = pos[nodo]
                for v in G.neighbors(nodo):
                    if v in visitados and v in pos:
                        linea_id = tuple(sorted([nodo, v]))
                        if linea_id not in lineas_dibujadas:
                            lineas_dibujadas.add(linea_id)
                            x2, y2 = pos[v]
                            cv2.line(img, (x, y), (x2, y2), color_exploracion, 2)
        
        for nodo in frontera:
            if nodo in pos:
                x, y = pos[nodo]
                for v in G.neighbors(nodo):
                    if v in pos and (v in visitados or v in frontera):
                        x2, y2 = pos[v]
                        cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 2)
        
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in pos and camino[i+1] in pos:
                    x1, y1 = pos[camino[i]]
                    x2, y2 = pos[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 4)
        
        if origen and origen in pos:
            x, y = pos[origen]
            cv2.line(img, (x-8, y), (x+8, y), (0, 255, 0), 2)
            cv2.line(img, (x, y-8), (x, y+8), (0, 255, 0), 2)
        
        if destino and destino in pos:
            x, y = pos[destino]
            cv2.line(img, (x-10, y-10), (x+10, y+10), (0, 0, 255), 2)
            cv2.line(img, (x-10, y+10), (x+10, y-10), (0, 0, 255), 2)
        
        return img
    
    def crear_frame_completo(self, estados):
        ciudades = ['Cochabamba', 'La Paz', 'Santa Cruz']
        algoritmos = ['DIJKSTRA', 'A*', 'RRT']
        
        frame_total = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        colores_fondo = {
            'DIJKSTRA': (20, 40, 60),
            'A*': (20, 60, 40),
            'RRT': (60, 40, 20)
        }
        
        for i, ciudad in enumerate(ciudades):
            for j, algo in enumerate(algoritmos):
                x_offset = j * self.cell_width
                y_offset = i * self.cell_height
                
                frame_total[y_offset:y_offset+self.cell_height, 
                           x_offset:x_offset+self.cell_width] = colores_fondo[algo]
                
                cv2.rectangle(frame_total, 
                            (x_offset, y_offset), 
                            (x_offset+self.cell_width-1, y_offset+self.cell_height-1),
                            (100, 100, 100), 2)
                
                cv2.putText(frame_total, ciudad, (x_offset+10, y_offset+30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                cv2.putText(frame_total, algo, (x_offset+self.cell_width-80, y_offset+30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
                
                if ciudad in estados and algo in estados[ciudad]:
                    estado = estados[ciudad][algo]
                    if estado:
                        visitados, frontera, camino, origen, destino, info = estado
                        img_celda = self.dibujar_algoritmo(ciudad, algo, visitados, frontera, camino, origen, destino)
                        frame_total[y_offset:y_offset+self.cell_height, 
                                   x_offset:x_offset+self.cell_width] = img_celda
                        
                        cv2.putText(frame_total, info, (x_offset+10, y_offset+self.cell_height-20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        
        return frame_total


class AlgoritmoParaCollage:
    def __init__(self, G, origen, destino, algoritmo_nombre, velocidad=0.02):
        self.G = G
        self.origen = origen
        self.destino = destino
        self.nombre = algoritmo_nombre
        self.velocidad = velocidad
        
        self.visitados = set()
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.distancia = 0
        self.tiempo_total = 0
        self.activo = True
        self.cola_estado = Queue()
        self.nodos_visitados_count = 0
        self.terminado = False
        
    def heuristica(self, u, v):
        x1, y1 = self.G.nodes[u]['x'], self.G.nodes[u]['y']
        x2, y2 = self.G.nodes[v]['x'], self.G.nodes[v]['y']
        return ((x2 - x1)**2 + (y2 - y1)**2)**0.5 * 111000
    
    def obtener_factor_calle(self, u, v):
        try:
            edge_data = self.G.edges[u, v, 0]
            tipo = edge_data.get('highway', 'unknown')
        except:
            for key in self.G[u][v]:
                edge_data = self.G.edges[u, v, key]
                tipo = edge_data.get('highway', 'unknown')
                break
        
        if isinstance(tipo, list):
            tipo = tipo[0] if tipo else 'unknown'
        
        factores = {
            'motorway': 0.2, 'motorway_link': 0.25, 'trunk': 0.3, 'trunk_link': 0.35,
            'primary': 0.5, 'primary_link': 0.55, 'secondary': 0.7, 'secondary_link': 0.75,
            'tertiary': 1.0, 'tertiary_link': 1.1,
            'residential': 3.0, 'living_street': 4.0,
            'service': 5.0, 'track': 6.0, 'unclassified': 3.5, 'road': 4.0
        }
        return factores.get(tipo, 3.0)
    
    def ejecutar_dijkstra(self):
        self.tiempo_inicio = time.time()
        dist = {self.origen: 0}
        prev = {self.origen: None}
        pq = [(0, self.origen)]
        
        while pq and self.activo:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            info = f"P:{self.pasos} N:{self.nodos_visitados_count}"
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy(), self.camino, info))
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
                self.terminado = True
                self.cola_estado.put(('finish', self.camino, self.tiempo_total, self.pasos, self.distancia, self.nodos_visitados_count))
                return
            
            for v in self.G.neighbors(u):
                if v in self.visitados:
                    continue
                
                peso = 1
                try:
                    peso = self.G.edges[u, v, 0].get('length', 1)
                except:
                    for key in self.G[u][v]:
                        peso = self.G.edges[u, v, key].get('length', 1)
                        break
                
                factor = self.obtener_factor_calle(u, v)
                nueva_dist = d + (peso * factor)
                
                if v not in dist or nueva_dist < dist[v]:
                    dist[v] = nueva_dist
                    prev[v] = u
                    heapq.heappush(pq, (nueva_dist, v))
                    if v not in self.visitados:
                        self.frontera.add(v)
    
    def ejecutar_astar(self):
        self.tiempo_inicio = time.time()
        g_score = {self.origen: 0}
        f_score = {self.origen: self.heuristica(self.origen, self.destino)}
        prev = {self.origen: None}
        pq = [(f_score[self.origen], self.origen)]
        
        while pq and self.activo:
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            self.nodos_visitados_count = len(self.visitados)
            if u in self.frontera:
                self.frontera.remove(u)
            
            info = f"P:{self.pasos} N:{self.nodos_visitados_count}"
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy(), self.camino, info))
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
                self.terminado = True
                self.cola_estado.put(('finish', self.camino, self.tiempo_total, self.pasos, self.distancia, self.nodos_visitados_count))
                return
            
            for v in self.G.neighbors(u):
                if v in self.visitados:
                    continue
                
                peso = 1
                try:
                    peso = self.G.edges[u, v, 0].get('length', 1)
                except:
                    for key in self.G[u][v]:
                        peso = self.G.edges[u, v, key].get('length', 1)
                        break
                
                factor = self.obtener_factor_calle(u, v)
                nuevo_g = g_score[u] + (peso * factor)
                
                if v not in g_score or nuevo_g < g_score[v]:
                    g_score[v] = nuevo_g
                    f_score[v] = nuevo_g + self.heuristica(v, self.destino)
                    prev[v] = u
                    heapq.heappush(pq, (f_score[v], v))
                    if v not in self.visitados:
                        self.frontera.add(v)
    
    def ejecutar_rrt(self):
        self.tiempo_inicio = time.time()
        arbol = {self.origen: None}
        nodos_rrt = [self.origen]
        self.visitados = set([self.origen])
        self.nodos_visitados_count = 1
        
        max_iteraciones = 3000
        goal_bias = 0.15
        
        posiciones = {}
        for node in self.G.nodes:
            posiciones[node] = (self.G.nodes[node]['x'], self.G.nodes[node]['y'])
        
        def distancia_euclidiana(a, b):
            x1, y1 = posiciones[a]
            x2, y2 = posiciones[b]
            return ((x2-x1)**2 + (y2-y1)**2)**0.5
        
        def nearest_node(target):
            min_dist = float('inf')
            nearest = self.origen
            for node in nodos_rrt:
                dist = distancia_euclidiana(node, target)
                if dist < min_dist:
                    min_dist = dist
                    nearest = node
            return nearest
        
        def steer(from_node, to_node):
            fx, fy = posiciones[from_node]
            tx, ty = posiciones[to_node]
            dx, dy = tx - fx, ty - fy
            dist = (dx*dx + dy*dy)**0.5
            
            if dist < 50:
                return to_node
            
            ratio = 50 / dist
            new_x = fx + dx * ratio
            new_y = fy + dy * ratio
            
            min_dist = float('inf')
            best_node = from_node
            for node, (nx, ny) in posiciones.items():
                d = (nx - new_x)**2 + (ny - new_y)**2
                if d < min_dist:
                    min_dist = d
                    best_node = node
            return best_node
        
        for i in range(max_iteraciones):
            if not self.activo:
                break
            
            self.pasos = i + 1
            
            if random.random() < goal_bias:
                q_rand = self.destino
            else:
                q_rand = random.choice(list(self.G.nodes))
            
            q_near = nearest_node(q_rand)
            q_new = steer(q_near, q_rand)
            
            if q_new != q_near and q_new not in arbol:
                arbol[q_new] = q_near
                nodos_rrt.append(q_new)
                self.visitados.add(q_new)
                self.nodos_visitados_count = len(nodos_rrt)
                
                info = f"I:{self.pasos} N:{self.nodos_visitados_count}"
                self.cola_estado.put(('update', self.visitados.copy(), set(), self.camino, info))
                time.sleep(self.velocidad)
                
                if q_new == self.destino or steer(q_new, self.destino) == self.destino:
                    if q_new != self.destino:
                        arbol[self.destino] = q_new
                        nodos_rrt.append(self.destino)
                    
                    camino = []
                    actual = self.destino
                    while actual is not None:
                        camino.append(actual)
                        actual = arbol.get(actual)
                    camino.reverse()
                    self.camino = camino
                    self.tiempo_total = time.time() - self.tiempo_inicio
                    self.terminado = True
                    self.cola_estado.put(('finish', self.camino, self.tiempo_total, self.pasos, 0, self.nodos_visitados_count))
                    return
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.terminado = True
        self.cola_estado.put(('finish', None, self.tiempo_total, self.pasos, float('inf'), self.nodos_visitados_count))
    
    def ejecutar(self):
        if self.nombre == 'DIJKSTRA':
            self.ejecutar_dijkstra()
        elif self.nombre == 'A*':
            self.ejecutar_astar()
        else:
            self.ejecutar_rrt()


def cargar_ciudades():
    """Carga las tres ciudades usando coordenadas directas (más robusto)"""
    ciudades_coords = {
        'Cochabamba': {
            'north': -17.30, 'south': -17.45,
            'east': -66.10, 'west': -66.25
        },
        'La Paz': {
            'north': -16.45, 'south': -16.55,
            'east': -68.10, 'west': -68.20
        },
        'Santa Cruz': {
            'north': -17.70, 'south': -17.85,
            'east': -63.10, 'west': -63.25
        }
    }
    
    grafos = {}
    os.makedirs("data", exist_ok=True)
    
    for ciudad, coords in ciudades_coords.items():
        archivo = f"data/{ciudad.lower().replace(' ', '_')}.graphml"
        
        if os.path.exists(archivo):
            print(f"📂 Cargando {ciudad} desde caché...")
            G = ox.load_graphml(archivo)
        else:
            print(f"🌍 Descargando {ciudad} desde OpenStreetMap...")
            try:
                G = ox.graph_from_bbox(
                    north=coords['north'], 
                    south=coords['south'],
                    east=coords['east'], 
                    west=coords['west'],
                    network_type='drive'
                )
                G = ox.convert.to_undirected(G)
                ox.save_graphml(G, archivo)
                print(f"   ✅ {ciudad} descargada y guardada")
            except Exception as e:
                print(f"   ❌ Error descargando {ciudad}: {e}")
                continue
        
        print(f"   📊 {ciudad}: {len(G.nodes):,} nodos, {len(G.edges):,} aristas")
        grafos[ciudad] = G
    
    return grafos


def obtener_pares_origen_destino(grafos):
    """Obtiene nodos origen y destino para cada ciudad"""
    pares = {}
    
    # Coordenadas de ejemplo (centro y zona sur)
    coordenadas = {
        'Cochabamba': {
            'centro': (-17.3935, -66.1570),
            'sur': (-17.4200, -66.1500)
        },
        'La Paz': {
            'centro': (-16.4958, -68.1336),
            'sur': (-16.5389, -68.0704)
        },
        'Santa Cruz': {
            'centro': (-17.7835, -63.1821),
            'sur': (-17.8100, -63.1700)
        }
    }
    
    for ciudad, G in grafos.items():
        if ciudad in coordenadas:
            coords = coordenadas[ciudad]
            origen = ox.distance.nearest_nodes(G, coords['centro'][1], coords['centro'][0])
            destino = ox.distance.nearest_nodes(G, coords['sur'][1], coords['sur'][0])
            pares[ciudad] = (origen, destino)
            print(f"📍 {ciudad}: origen={origen}, destino={destino}")
    
    return pares


def simulacion_collage():
    """Ejecuta la simulación collage 3x3"""
    
    print("\n" + "="*60)
    print("🎨 SIMULACIÓN COLLAGE 3x3 - Path Planning")
    print("   La Paz | Cochabamba | Santa Cruz")
    print("="*60)
    
    # Cargar ciudades
    grafos = cargar_ciudades()
    
    if len(grafos) == 0:
        print("❌ No se pudo cargar ninguna ciudad. Verifica tu conexión a internet.")
        return
    
    # Obtener pares origen-destino
    pares = obtener_pares_origen_destino(grafos)
    
    # Crear visualizador collage
    vis_collage = VisualizadorCollage(grafos, width=1920, height=1080)
    
    # Configurar velocidad
    print("\n🐢 Velocidad de simulación:")
    print("1. Lenta (0.05s por paso) - Mejor para explicar")
    print("2. Normal (0.02s por paso)")
    print("3. Rápida (0.01s por paso)")
    op_vel = input("👉 Elige (1-3): ").strip()
    
    velocidades = {'1': 0.05, '2': 0.02, '3': 0.01}
    velocidad = velocidades.get(op_vel, 0.02)
    
    # Inicializar algoritmos
    algoritmos = {}
    threads = {}
    
    print("\n🚀 Inicializando 9 simulaciones en paralelo...")
    
    for ciudad, G in grafos.items():
        origen, destino = pares[ciudad]
        algoritmos[ciudad] = {}
        threads[ciudad] = {}
        
        for algo_nombre in ['DIJKSTRA', 'A*', 'RRT']:
            algo = AlgoritmoParaCollage(G, origen, destino, algo_nombre, velocidad)
            algoritmos[ciudad][algo_nombre] = algo
            thread = Thread(target=algo.ejecutar)
            thread.daemon = True
            threads[ciudad][algo_nombre] = thread
            thread.start()
    
    # Ventana
    cv2.namedWindow('COLLAGE 3x3 - Path Planning | Dijkstra | A* | RRT', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('COLLAGE 3x3 - Path Planning | Dijkstra | A* | RRT', 1920, 1080)
    
    # Estados
    estados = {
        'Cochabamba': {'DIJKSTRA': None, 'A*': None, 'RRT': None},
        'La Paz': {'DIJKSTRA': None, 'A*': None, 'RRT': None},
        'Santa Cruz': {'DIJKSTRA': None, 'A*': None, 'RRT': None}
    }
    
    finalizados = 0
    total_algoritmos = len(grafos) * 3
    
    print("\n🎬 SIMULACIÓN INICIADA - Presiona 'q' para salir")
    print("="*60)
    
    try:
        while finalizados < total_algoritmos:
            for ciudad in ['Cochabamba', 'La Paz', 'Santa Cruz']:
                if ciudad not in algoritmos:
                    continue
                for algo_nombre in ['DIJKSTRA', 'A*', 'RRT']:
                    algo = algoritmos[ciudad][algo_nombre]
                    if not algo.cola_estado.empty():
                        msg = algo.cola_estado.get()
                        
                        if msg[0] == 'update':
                            _, visitados, frontera, camino, info = msg
                            estados[ciudad][algo_nombre] = (visitados, frontera, camino, 
                                                           algo.origen, algo.destino, info)
                        elif msg[0] == 'finish':
                            finalizados += 1
                            _, camino, tiempo, pasos, distancia, nodos = msg
                            estado_final = (set(), set(), camino, algo.origen, algo.destino, 
                                           f"FIN {tiempo:.1f}s {pasos}p")
                            estados[ciudad][algo_nombre] = estado_final
                            dist_str = f"{distancia/1000:.2f}km" if distancia != float('inf') else "N/A"
                            print(f"✅ {ciudad} - {algo_nombre}: {tiempo:.2f}s, {pasos} pasos, {nodos} nodos, {dist_str}")
            
            frame = vis_collage.crear_frame_completo(estados)
            
            cv2.putText(frame, "COMPARACION DE ALGORITMOS DE PATH PLANNING", 
                       (400, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
            
            cv2.imshow('COLLAGE 3x3 - Path Planning | Dijkstra | A* | RRT', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                for ciudad in algoritmos:
                    for algo in algoritmos[ciudad].values():
                        algo.activo = False
                break
            
            time.sleep(0.01)
    
    finally:
        cv2.destroyAllWindows()
        print("\n" + "="*60)
        print("📊 RESUMEN FINAL")
        print("="*60)
        
        for ciudad in ['Cochabamba', 'La Paz', 'Santa Cruz']:
            if ciudad not in algoritmos:
                continue
            print(f"\n📍 {ciudad}:")
            for algo_nombre in ['DIJKSTRA', 'A*', 'RRT']:
                algo = algoritmos[ciudad][algo_nombre]
                if algo.terminado:
                    estado = "✅" if algo.distancia != float('inf') else "⚠️"
                    dist_str = f"{algo.distancia/1000:.2f}km" if algo.distancia != float('inf') else "N/A"
                    print(f"   {estado} {algo_nombre}: {algo.tiempo_total:.2f}s | {algo.pasos} pasos | {dist_str}")


def main():
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    SIMULADOR COLLAGE 3x3                         ║
    ║                  PATH PLANNING - BOLIVIA                         ║
    ║                                                                  ║
    ║     Filas:     Cochabamba  |  La Paz  |  Santa Cruz              ║
    ║     Columnas:  Dijkstra    |  A*       |  RRT                    ║
    ║                                                                  ║
    ║     Colores:   🔶 Naranja = Dijkstra                             ║
    ║                🟢 Verde    = A*                                  ║
    ║                🔵 Azul     = RRT                                 ║
    ║                                                                  ║
    ║     🟡 Amarillo = Frontera de exploración                        ║
    ║     ⬜ Blanco   = Ruta final                                     ║
    ║     🟢 Verde    = Origen (S)                                     ║
    ║     🔴 Rojo     = Destino (E)                                    ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    simulacion_collage()


if __name__ == "__main__":
    main()