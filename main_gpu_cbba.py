#!/usr/bin/env python3
"""
Comparación de algoritmos: Dijkstra vs A* vs RRT
VERSIÓN COMPLETA - Con grabación de video y registro de simulaciones
COCHABAMBA, BOLIVIA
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
from datetime import datetime
import csv
import pandas as pd

# Configurar estilo oscuro
plt.style.use('dark_background')

class GrabadorVideo:
    """Clase para grabar videos de las simulaciones"""
    
    def __init__(self, nombre_base="simulacion"):
        self.carpeta_videos = "videos"
        self.carpeta_capturas = "capturas"
        os.makedirs(self.carpeta_videos, exist_ok=True)
        os.makedirs(self.carpeta_capturas, exist_ok=True)
        
        self.nombre_base = nombre_base
        self.grabando = False
        self.video_writer = None
        self.frame_count = 0
        self.fps = 10
        self.resolucion = (1920, 1080)
        
    def iniciar_grabacion(self, simulacion_id):
        """Inicia la grabación de un video"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.carpeta_videos}/{self.nombre_base}_{simulacion_id}_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(filename, fourcc, self.fps, self.resolucion)
        self.grabando = True
        self.frame_count = 0
        print(f"🎥 Grabando video: {filename}")
        return filename
    
    def agregar_frame(self, frame):
        """Agrega un frame al video"""
        if self.grabando and self.video_writer is not None:
            # Redimensionar si es necesario
            if frame.shape[1] != self.resolucion[0] or frame.shape[0] != self.resolucion[1]:
                frame = cv2.resize(frame, self.resolucion)
            self.video_writer.write(frame)
            self.frame_count += 1
    
    def detener_grabacion(self):
        """Detiene la grabación y guarda el video"""
        if self.video_writer is not None:
            self.video_writer.release()
            print(f"✅ Video guardado: {self.frame_count} frames")
            self.grabando = False
            self.video_writer = None

class RegistroSimulaciones:
    """Clase para guardar registro de todas las simulaciones"""
    
    def __init__(self, archivo="registro_simulaciones.csv", ciudad="Cochabamba"):
        self.archivo = archivo
        self.ciudad = ciudad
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
    
    def crear_si_no_existe(self):
        """Crea el archivo CSV si no existe"""
        if not os.path.exists(self.archivo):
            with open(self.archivo, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(self.campos)
            print(f"📊 Archivo de registro creado: {self.archivo} para {self.ciudad}")
    
    def cargar_ultimo_id(self):
        """Carga el último ID de simulación usado"""
        try:
            df = pd.read_csv(self.archivo)
            if not df.empty:
                self.simulacion_actual = df['simulacion_id'].max() + 1
            else:
                self.simulacion_actual = 1
        except:
            self.simulacion_actual = 1
    
    def guardar_resultado(self, algoritmo, origen, destino, exito, tiempo, 
                          iteraciones, distancia, visitados, camino):
        """Guarda los resultados de una simulación"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        distancia_km = distancia / 1000 if distancia != float('inf') else 0
        velocidad = iteraciones / tiempo if tiempo > 0 else 0
        longitud_camino = len(camino) if camino else 0
        
        fila = [
            self.simulacion_actual,
            timestamp,
            self.ciudad,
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
        
        print(f"📝 Registro guardado: {algoritmo} (Simulación #{self.simulacion_actual} - {self.ciudad})")
    
    def incrementar_simulacion(self):
        """Incrementa el contador de simulación"""
        self.simulacion_actual += 1
        return self.simulacion_actual
    
    def mostrar_estadisticas(self):
        """Muestra estadísticas resumidas de todas las simulaciones"""
        try:
            df = pd.read_csv(self.archivo)
            if df.empty:
                print("📊 No hay datos registrados aún")
                return
            
            print("\n" + "="*60)
            print("📊 ESTADÍSTICAS GLOBALES")
            print("="*60)
            print(f"Total simulaciones: {len(df)}")
            print(f"Rango fechas: {df['timestamp'].min()} → {df['timestamp'].max()}")
            print(f"Ciudades: {df['ciudad'].unique()}")
            
            print("\n📈 Por algoritmo:")
            for algo in df['algoritmo'].unique():
                algo_df = df[df['algoritmo'] == algo]
                exito_pct = (algo_df['exito'] == True).mean() * 100
                print(f"\n  {algo}:")
                print(f"    • Ejecuciones: {len(algo_df)}")
                print(f"    • Éxito: {exito_pct:.1f}%")
                print(f"    • Tiempo promedio: {algo_df['tiempo_segundos'].mean():.2f}s")
                print(f"    • Iteraciones promedio: {algo_df['iteraciones_pasos'].mean():.0f}")
                if algo != 'RRT':
                    print(f"    • Distancia promedio: {algo_df['distancia_km'].mean():.2f}km")
            
            print("="*60)
        except Exception as e:
            print(f"Error al leer estadísticas: {e}")

class VisualizadorGPU:
    def __init__(self, G, width=1920, height=1080):
        self.G = G
        self.width = width
        self.height = height
        
        self.nodes = list(G.nodes(data=True))
        self.xs = [data['x'] for _, data in self.nodes]
        self.ys = [data['y'] for _, data in self.nodes]
        
        self.x_min, self.x_max = min(self.xs), max(self.xs)
        self.y_min, self.y_max = min(self.ys), max(self.ys)
        
        rango_x = self.x_max - self.x_min
        rango_y = self.y_max - self.y_min
        self.x_scale = width / rango_x
        self.y_scale = height / rango_y
        
        self.posiciones = {}
        for node, data in self.nodes:
            x = int((data['x'] - self.x_min) * self.x_scale)
            y = int((data['y'] - self.y_min) * self.y_scale)
            self.posiciones[node] = (x, y)
        
        self.aristas_por_tipo = {
            'autopista': [],
            'principal': [],
            'normal': [],
            'residencial': []
        }
        
        for u, v, data in G.edges(data=True):
            if u in self.posiciones and v in self.posiciones:
                arista = (self.posiciones[u], self.posiciones[v])
                tipo = data.get('highway', 'unknown')
                
                if isinstance(tipo, list):
                    tipo = tipo[0] if tipo else 'unknown'
                
                if tipo in ['motorway', 'motorway_link', 'trunk', 'trunk_link']:
                    self.aristas_por_tipo['autopista'].append(arista)
                elif tipo in ['primary', 'primary_link', 'secondary', 'secondary_link']:
                    self.aristas_por_tipo['principal'].append(arista)
                elif tipo in ['tertiary', 'tertiary_link']:
                    self.aristas_por_tipo['normal'].append(arista)
                else:
                    self.aristas_por_tipo['residencial'].append(arista)
        
        self.mapa_base = self.crear_mapa_base()
        
    def crear_mapa_base(self):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        for (x1, y1), (x2, y2) in self.aristas_por_tipo['residencial']:
            cv2.line(img, (x1, y1), (x2, y2), (20, 20, 20), 1)
        
        for (x1, y1), (x2, y2) in self.aristas_por_tipo['normal']:
            cv2.line(img, (x1, y1), (x2, y2), (40, 40, 40), 1)
        
        for (x1, y1), (x2, y2) in self.aristas_por_tipo['principal']:
            cv2.line(img, (x1, y1), (x2, y2), (60, 60, 60), 2)
        
        for (x1, y1), (x2, y2) in self.aristas_por_tipo['autopista']:
            cv2.line(img, (x1, y1), (x2, y2), (100, 100, 100), 3)
        
        return img
    
    def dibujar_estado_dijkstra(self, visitados, frontera, camino=None, origen=None, destino=None):
        img = self.mapa_base.copy()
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
                            cv2.line(img, (x, y), (x2, y2), (50, 100, 255), 2)
        
        for nodo in frontera:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.posiciones and (v in visitados or v in frontera):
                        x2, y2 = self.posiciones[v]
                        cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 3)
        
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
        
        self._dibujar_origen_destino(img, origen, destino)
        return img
    
    def dibujar_estado_astar(self, visitados, frontera, camino=None, origen=None, destino=None):
        img = self.mapa_base.copy()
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
                            cv2.line(img, (x, y), (x2, y2), (50, 255, 100), 2)
        
        for nodo in frontera:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.posiciones and (v in visitados or v in frontera):
                        x2, y2 = self.posiciones[v]
                        cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 3)
        
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
        
        self._dibujar_origen_destino(img, origen, destino)
        return img
    
    def dibujar_estado_rrt(self, arbol, nodos_rrt, camino=None, origen=None, destino=None):
        img = self.mapa_base.copy()
        
        for hijo, padre in arbol.items():
            if padre is not None and hijo in self.posiciones and padre in self.posiciones:
                x1, y1 = self.posiciones[hijo]
                x2, y2 = self.posiciones[padre]
                cv2.line(img, (x1, y1), (x2, y2), (255, 100, 50), 2)
        
        for nodo in nodos_rrt:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                cv2.circle(img, (x, y), 2, (200, 100, 0), -1)
        
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
        
        self._dibujar_origen_destino(img, origen, destino)
        return img
    
    def _dibujar_origen_destino(self, img, origen, destino):
        if origen and origen in self.posiciones:
            x, y = self.posiciones[origen]
            cv2.line(img, (x-10, y), (x+10, y), (0, 255, 0), 3)
            cv2.line(img, (x, y-10), (x, y+10), (0, 255, 0), 3)
            cv2.putText(img, "S", (x+15, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            cv2.line(img, (x-12, y-12), (x+12, y+12), (0, 0, 255), 3)
            cv2.line(img, (x-12, y+12), (x+12, y-12), (0, 0, 255), 3)
            cv2.putText(img, "E", (x+15, y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    
    def crear_frame_combinado(self, img_d, img_a, img_r, info_d, info_a, info_r, tiempo_total):
        """Crea un frame combinado con los tres algoritmos"""
        h_d, w_d = img_d.shape[:2]
        h_a, w_a = img_a.shape[:2]
        h_r, w_r = img_r.shape[:2]
        
        alto_max = max(h_d, h_a, h_r)
        ancho_total = w_d + w_a + w_r
        
        combo = np.zeros((alto_max, ancho_total, 3), dtype=np.uint8)
        combo[:h_d, :w_d] = img_d
        combo[:h_a, w_d:w_d+w_a] = img_a
        combo[:h_r, w_d+w_a:w_d+w_a+w_r] = img_r
        
        # Añadir información
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(combo, f"DIJKSTRA - {info_d}", (20, 40), font, 0.6, (255,255,255), 2)
        cv2.putText(combo, f"A* - {info_a}", (w_d + 20, 40), font, 0.6, (255,255,255), 2)
        cv2.putText(combo, f"RRT - {info_r}", (w_d + w_a + 20, 40), font, 0.6, (255,255,255), 2)
        cv2.putText(combo, f"Tiempo total: {tiempo_total:.1f}s", (20, alto_max-20), font, 0.6, (200,200,200), 2)
        
        return combo

class AlgoritmoDijkstra:
    def __init__(self, G, visualizador, origen, destino, velocidad=0.02):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.velocidad = velocidad
        self.nombre = "DIJKSTRA"
        
        self.visitados = set()
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.distancia = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.activo = True
        self.cola_estado = Queue()
        self.penalizaciones = {}
        self.nodos_visitados_count = 0
    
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
    
    def ejecutar(self):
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
                self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, self.distancia, self.nodos_visitados_count))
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
                if v in self.penalizaciones:
                    factor *= self.penalizaciones[v]
                
                nueva_dist = d + (peso * factor)
                
                if v not in dist or nueva_dist < dist[v]:
                    dist[v] = nueva_dist
                    prev[v] = u
                    heapq.heappush(pq, (nueva_dist, v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, float('inf'), self.nodos_visitados_count))

class AlgoritmoAStar:
    def __init__(self, G, visualizador, origen, destino, velocidad=0.02):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.velocidad = velocidad
        self.nombre = "A*"
        
        self.visitados = set()
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.distancia = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.activo = True
        self.cola_estado = Queue()
        self.penalizaciones = {}
        self.nodos_visitados_count = 0
    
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
    
    def ejecutar(self):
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
                self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, self.distancia, self.nodos_visitados_count))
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
                if v in self.penalizaciones:
                    factor *= self.penalizaciones[v]
                
                nuevo_g = g_score[u] + (peso * factor)
                
                if v not in g_score or nuevo_g < g_score[v]:
                    g_score[v] = nuevo_g
                    f_score[v] = nuevo_g + self.heuristica(v, self.destino)
                    prev[v] = u
                    heapq.heappush(pq, (f_score[v], v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, float('inf'), self.nodos_visitados_count))

class AlgoritmoRRT:
    def __init__(self, G, visualizador, origen, destino, velocidad=0.02):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.velocidad = velocidad
        self.nombre = "RRT"
        
        self.arbol = {origen: None}
        self.nodos_rrt = [origen]
        self.visitados = set([origen])
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.activo = True
        self.cola_estado = Queue()
        
        self.max_iteraciones = 5000
        self.goal_bias = 0.15
        self.step_size = 50
        self.nodos_visitados_count = 1
        
    def sample_random_node(self):
        if random.random() < self.goal_bias:
            return self.destino
        else:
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
        
        dx = tx - fx
        dy = ty - fy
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
            if not self.activo:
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
                
                if i % 10 == 0:
                    self.cola_estado.put(('update', self.arbol.copy(), self.nodos_rrt.copy()))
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
                    self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, 0, self.nodos_visitados_count))
                    return
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, float('inf'), self.nodos_visitados_count))

def carrera_tres_algoritmos(G, origen=None, destino=None, velocidad=0.02, grabar_video=False):
    if origen is None or destino is None:
        nodos = list(G.nodes)
        origen = random.choice(nodos)
        destino = random.choice(nodos)
        while destino == origen and len(nodos) > 1:
            destino = random.choice(nodos)
    
    # Inicializar registro
    registro = RegistroSimulaciones(ciudad="Cochabamba")
    simulacion_id = registro.simulacion_actual
    
    print("\n" + "=" * 100)
    print(f"🏁 SIMULACIÓN #{simulacion_id}: COCHABAMBA, BOLIVIA")
    print("=" * 100)
    print(f"📍 ORIGEN: {origen}")
    print(f"📍 DESTINO: {destino}")
    print(f"🐢 Velocidad: {velocidad*1000:.0f}ms por paso")
    print(f"🎥 Grabación: {'SÍ' if grabar_video else 'NO'}")
    print("🎨 Colores: 🟧 Naranja = Dijkstra | 🟩 Verde = A* | 🟦 Azul = RRT")
    print("=" * 100)
    
    vis = VisualizadorGPU(G)
    
    # Inicializar grabador si es necesario
    grabador = None
    if grabar_video:
        grabador = GrabadorVideo(f"simulacion_{simulacion_id}")
        grabador.iniciar_grabacion(simulacion_id)
    
    # Crear ventanas
    cv2.namedWindow('DIJKSTRA', cv2.WINDOW_NORMAL)
    cv2.namedWindow('A*', cv2.WINDOW_NORMAL)
    cv2.namedWindow('RRT', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('DIJKSTRA', 640, 480)
    cv2.resizeWindow('A*', 640, 480)
    cv2.resizeWindow('RRT', 640, 480)
    cv2.moveWindow('DIJKSTRA', 50, 50)
    cv2.moveWindow('A*', 700, 50)
    cv2.moveWindow('RRT', 1350, 50)
    
    # Crear algoritmos
    dijkstra = AlgoritmoDijkstra(G, vis, origen, destino, velocidad)
    astar = AlgoritmoAStar(G, vis, origen, destino, velocidad)
    rrt = AlgoritmoRRT(G, vis, origen, destino, velocidad)
    
    # Iniciar hilos
    thread_d = Thread(target=dijkstra.ejecutar)
    thread_a = Thread(target=astar.ejecutar)
    thread_r = Thread(target=rrt.ejecutar)
    thread_d.daemon = True
    thread_a.daemon = True
    thread_r.daemon = True
    thread_d.start()
    thread_a.start()
    thread_r.start()
    
    finalizados = 0
    resultados = []
    ultima_img_d = None
    ultima_img_a = None
    ultima_img_r = None
    tiempo_inicio = time.time()
    
    try:
        while finalizados < 3:
            # Dijkstra
            if not dijkstra.cola_estado.empty():
                msg = dijkstra.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_d = vis.dibujar_estado_dijkstra(msg[1], msg[2], dijkstra.camino, origen, destino)
                    t = time.time() - tiempo_inicio
                    info = f"P:{dijkstra.pasos} V:{len(dijkstra.visitados)} T:{t:.1f}s"
                    cv2.putText(ultima_img_d, info, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                elif msg[0] == 'camino':
                    ultima_img_d = vis.dibujar_estado_dijkstra(dijkstra.visitados, dijkstra.frontera, msg[1], origen, destino)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
                    exito = msg[4] != float('inf')
                    registro.guardar_resultado(
                        msg[1], origen, destino, exito, msg[2], msg[3], 
                        msg[4] if exito else 0, msg[5], msg[1] if exito else None
                    )
                    print(f"\n✅ {msg[1]} terminó en {msg[2]:.2f}s")
            
            # A*
            if not astar.cola_estado.empty():
                msg = astar.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_a = vis.dibujar_estado_astar(msg[1], msg[2], astar.camino, origen, destino)
                    t = time.time() - tiempo_inicio
                    info = f"P:{astar.pasos} V:{len(astar.visitados)} T:{t:.1f}s"
                    cv2.putText(ultima_img_a, info, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    cv2.imshow('A*', ultima_img_a)
                elif msg[0] == 'camino':
                    ultima_img_a = vis.dibujar_estado_astar(astar.visitados, astar.frontera, msg[1], origen, destino)
                    cv2.imshow('A*', ultima_img_a)
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
                    exito = msg[4] != float('inf')
                    registro.guardar_resultado(
                        msg[1], origen, destino, exito, msg[2], msg[3], 
                        msg[4] if exito else 0, msg[5], msg[1] if exito else None
                    )
                    print(f"\n✅ {msg[1]} terminó en {msg[2]:.2f}s")
            
            # RRT
            if not rrt.cola_estado.empty():
                msg = rrt.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_r = vis.dibujar_estado_rrt(msg[1], msg[2], rrt.camino, origen, destino)
                    t = time.time() - tiempo_inicio
                    info = f"I:{rrt.pasos} N:{len(rrt.nodos_rrt)} T:{t:.1f}s"
                    cv2.putText(ultima_img_r, info, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    cv2.imshow('RRT', ultima_img_r)
                elif msg[0] == 'camino':
                    ultima_img_r = vis.dibujar_estado_rrt(rrt.arbol, rrt.nodos_rrt, msg[1], origen, destino)
                    cv2.imshow('RRT', ultima_img_r)
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
                    exito = msg[4] != float('inf')
                    registro.guardar_resultado(
                        msg[1], origen, destino, exito, msg[2], msg[3], 
                        msg[4] if exito else 0, msg[5], msg[1] if exito else None
                    )
                    print(f"\n✅ {msg[1]} terminó en {msg[2]:.2f}s")
            
            # Crear frame combinado para video
            if grabador and ultima_img_d is not None and ultima_img_a is not None and ultima_img_r is not None:
                info_d = f"P:{dijkstra.pasos} V:{len(dijkstra.visitados)}"
                info_a = f"P:{astar.pasos} V:{len(astar.visitados)}"
                info_r = f"I:{rrt.pasos} N:{len(rrt.nodos_rrt)}"
                frame_combo = vis.crear_frame_combinado(
                    ultima_img_d, ultima_img_a, ultima_img_r,
                    info_d, info_a, info_r, time.time() - tiempo_inicio
                )
                grabador.agregar_frame(frame_combo)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                dijkstra.activo = astar.activo = rrt.activo = False
                break
            
            time.sleep(0.01)
    
    finally:
        if grabador:
            grabador.detener_grabacion()
        cv2.destroyAllWindows()
        registro.incrementar_simulacion()
    
    print("\n📊 RESULTADOS SIMULACIÓN #{}".format(simulacion_id))
    print("=" * 50)
    for r in resultados:
        estado = "✅" if r[3] != float('inf') else "❌"
        dist_str = f"{r[3]/1000:.2f}km" if r[3] != float('inf') else "N/A"
        print(f"{estado} {r[0]}: {r[1]:.2f}s | {r[2]} pasos | {dist_str} | {r[4]} nodos")
    print("=" * 50)

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     SISTEMA COMPLETO DE SIMULACIÓN                          ║
    ║     DIJKSTRA vs A* vs RRT                                   ║
    ║     COCHABAMBA, BOLIVIA                                      ║
    ║     📸 Capturas | 🎥 Videos | 📊 Registro CSV               ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    os.makedirs("data", exist_ok=True)
    archivo_mapa = "data/cochabamba.graphml"
    
    if os.path.exists(archivo_mapa):
        print("📂 Cargando mapa guardado de Cochabamba...")
        G = ox.load_graphml(archivo_mapa)
    else:
        print("🌍 Descargando mapa de Cochabamba, Bolivia...")
        G = ox.graph_from_place("Cochabamba, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo_mapa)
        print("💾 Mapa guardado")
    
    print(f"✅ Mapa: {len(G.nodes):,} nodos, {len(G.edges):,} calles")
    
    while True:
        print("\n" + "="*50)
        print("1. 🏁 SIMULACIÓN NORMAL")
        print("2. 🎥 SIMULACIÓN CON GRABACIÓN DE VIDEO")
        print("3. 🎯 RUTA ESPECÍFICA (Plaza Principal → Cala Cala)")
        print("4. 📊 VER ESTADÍSTICAS")
        print("5. ⚡ AJUSTAR VELOCIDAD")
        print("6. 📁 VER ARCHIVOS GENERADOS")
        print("7. 🚪 SALIR")
        print("="*50)
        
        opcion = input("👉 Opción: ").strip()
        
        if opcion == "1":
            carrera_tres_algoritmos(G, velocidad=0.02, grabar_video=False)
        elif opcion == "2":
            carrera_tres_algoritmos(G, velocidad=0.02, grabar_video=True)
        elif opcion == "3":
            try:
                # Coordenadas aproximadas de Cochabamba
                # Plaza Principal 14 de Septiembre (centro)
                centro_coords = (-17.3935, -66.1570)
                # Cala Cala (zona norte)
                cala_cala_coords = (-17.3676, -66.1497)
                
                print("\n📍 Rutas disponibles:")
                print("1. Plaza Principal → Cala Cala")
                print("2. Cala Cala → Plaza Principal")
                print("3. Aleatoria")
                
                ruta_op = input("👉 Elige ruta: ").strip()
                
                if ruta_op == "1":
                    o = ox.distance.nearest_nodes(G, centro_coords[1], centro_coords[0])
                    d = ox.distance.nearest_nodes(G, cala_cala_coords[1], cala_cala_coords[0])
                elif ruta_op == "2":
                    o = ox.distance.nearest_nodes(G, cala_cala_coords[1], cala_cala_coords[0])
                    d = ox.distance.nearest_nodes(G, centro_coords[1], centro_coords[0])
                else:
                    nodos = list(G.nodes)
                    o = random.choice(nodos)
                    d = random.choice(nodos)
                    while d == o:
                        d = random.choice(nodos)
                
                print("\n🎥 ¿Grabar video? (s/n): ", end="")
                grabar = input().strip().lower() == 's'
                print("\nVelocidad:")
                print("1. Lenta (0.05s)")
                print("2. Normal (0.02s)")
                print("3. Rápida (0.01s)")
                v_op = input("👉 Elige: ")
                vel = 0.02
                if v_op == "1":
                    vel = 0.05
                elif v_op == "2":
                    vel = 0.02
                elif v_op == "3":
                    vel = 0.01
                carrera_tres_algoritmos(G, o, d, velocidad=vel, grabar_video=grabar)
            except Exception as e:
                print(f"❌ Error: {e}")
        elif opcion == "4":
            registro = RegistroSimulaciones(ciudad="Cochabamba")
            registro.mostrar_estadisticas()
        elif opcion == "5":
            try:
                vel = float(input("Velocidad en segundos (0.01-0.1): "))
                print("\n🎥 ¿Grabar video? (s/n): ", end="")
                grabar = input().strip().lower() == 's'
                carrera_tres_algoritmos(G, velocidad=vel, grabar_video=grabar)
            except:
                print("Valor inválido")
        elif opcion == "6":
            print("\n📁 Archivos generados:")
            os.system('ls -lh capturas/ videos/ *.csv 2>/dev/null || echo "No hay archivos"')
        elif opcion == "7":
            print("\n👋 ¡Hasta luego!")
            break

if __name__ == "__main__":
    main()
