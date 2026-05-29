#!/usr/bin/env python3
"""
Comparación de algoritmos: A* vs Dijkstra en La Paz, Bolivia
VERSIÓN LENTA - Para apreciar la exploración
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

# Configurar estilo oscuro
plt.style.use('dark_background')

class VisualizadorGPU:
    def __init__(self, G, width=1920, height=1080):
        self.G = G
        self.width = width
        self.height = height
        
        self.carpeta_capturas = "capturas"
        os.makedirs(self.carpeta_capturas, exist_ok=True)
        print(f"📸 Capturas en: {self.carpeta_capturas}/")
        
        self.nodes = list(G.nodes(data=True))
        self.xs = [data['x'] for _, data in self.nodes]
        self.ys = [data['y'] for _, data in self.nodes]
        
        self.x_min, self.x_max = min(self.xs), max(self.xs)
        self.y_min, self.y_max = min(self.ys), max(self.ys)
        
        rango_x = self.x_max - self.x_min
        rango_y = self.y_max - self.y_min
        self.x_scale = width / rango_x
        self.y_scale = height / rango_y
        
        print(f"📐 Dimensiones: {rango_x/1000:.1f}km x {rango_y/1000:.1f}km")
        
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
                            cv2.line(img, (x, y), (x2, y2), (50, 100, 255), 2)
        
        # Frontera
        lineas_frontera = set()
        for nodo in frontera:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                for v in self.G.neighbors(nodo):
                    if v in self.posiciones and (v in visitados or v in frontera):
                        linea_id = tuple(sorted([nodo, v]))
                        if linea_id not in lineas_frontera and linea_id not in lineas_dibujadas:
                            lineas_frontera.add(linea_id)
                            x2, y2 = self.posiciones[v]
                            cv2.line(img, (x, y), (x2, y2), (0, 255, 255), 3)
        
        # Camino final
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 5)
        
        # Origen
        if origen and origen in self.posiciones:
            x, y = self.posiciones[origen]
            cv2.line(img, (x-10, y), (x+10, y), (0, 255, 0), 3)
            cv2.line(img, (x, y-10), (x, y+10), (0, 255, 0), 3)
            cv2.putText(img, "S", (x+15, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        
        # Destino
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            cv2.line(img, (x-12, y-12), (x+12, y+12), (0, 0, 255), 3)
            cv2.line(img, (x-12, y+12), (x+12, y-12), (0, 0, 255), 3)
            cv2.putText(img, "E", (x+15, y+15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        return img
    
    def guardar_captura(self, img_d, img_a, res_d, res_a):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        h_d, w_d = img_d.shape[:2]
        h_a, w_a = img_a.shape[:2]
        h_max = max(h_d, h_a)
        
        combo = np.zeros((h_max, w_d + w_a, 3), dtype=np.uint8)
        combo[:h_d, :w_d] = img_d
        combo[:h_a, w_d:w_d+w_a] = img_a
        
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(combo, f"DIJKSTRA - {res_d[1]:.2f}s | {res_d[2]} pasos | {res_d[3]:.0f}m", 
                   (20, 40), font, 0.7, (255,255,255), 2)
        cv2.putText(combo, f"A* - {res_a[1]:.2f}s | {res_a[2]} pasos | {res_a[3]:.0f}m", 
                   (w_d + 20, 40), font, 0.7, (255,255,255), 2)
        
        filename = f"capturas/carrera_{timestamp}.png"
        cv2.imwrite(filename, combo)
        print(f"📸 Captura: {filename}")

class AlgoritmoRapido:
    def __init__(self, G, visualizador, origen, destino, nombre, velocidad=0.05):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.nombre = nombre
        self.velocidad = velocidad  # Control de velocidad
        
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
        self.timeout = 600
    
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
            'motorway': 0.2, 'motorway_link': 0.25,
            'trunk': 0.3, 'trunk_link': 0.35,
            'primary': 0.5, 'primary_link': 0.55,
            'secondary': 0.7, 'secondary_link': 0.75,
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
        ultima_actualizacion = time.time()
        
        while pq and self.activo:
            if time.time() - self.tiempo_inicio > self.timeout:
                print(f"⚠️ {self.nombre}: Timeout alcanzado ({self.timeout}s)")
                break
            
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            if u in self.frontera:
                self.frontera.remove(u)
            
            # Actualizar CADA PASO para ver el progreso lento
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
            
            # Pausa para hacerlo más lento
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
                self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, self.distancia))
                print(f"✅ {self.nombre} ENCONTRÓ DESTINO!")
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
        self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, float('inf')))
        print(f"❌ {self.nombre} NO encontró destino después de {self.tiempo_total:.1f}s")
    
    def ejecutar_astar(self):
        self.tiempo_inicio = time.time()
        
        g_score = {self.origen: 0}
        f_score = {self.origen: self.heuristica(self.origen, self.destino)}
        prev = {self.origen: None}
        pq = [(f_score[self.origen], self.origen)]
        ultima_actualizacion = time.time()
        
        while pq and self.activo:
            if time.time() - self.tiempo_inicio > self.timeout:
                print(f"⚠️ {self.nombre}: Timeout alcanzado ({self.timeout}s)")
                break
            
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            self.visitados.add(u)
            if u in self.frontera:
                self.frontera.remove(u)
            
            # Actualizar CADA PASO para ver el progreso lento
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
            
            # Pausa para hacerlo más lento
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
                self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, self.distancia))
                print(f"✅ {self.nombre} ENCONTRÓ DESTINO!")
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
                
                for vecino in list(self.G.neighbors(v))[:3]:
                    try:
                        factor_vecino = self.obtener_factor_calle(v, vecino)
                        if factor_vecino < 0.4:
                            factor *= 0.8
                            break
                    except:
                        continue
                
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
        self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, float('inf')))
        print(f"❌ {self.nombre} NO encontró destino después de {self.tiempo_total:.1f}s")
    
    def iniciar(self):
        thread = Thread(target=self.ejecutar_dijkstra if self.nombre=="DIJKSTRA" else self.ejecutar_astar)
        thread.daemon = True
        thread.start()
        return thread

def carrera_gpu(G, origen=None, destino=None, velocidad=0.05):
    if origen is None or destino is None:
        nodos = list(G.nodes)
        origen = random.choice(nodos)
        destino = random.choice(nodos)
        while destino == origen and len(nodos) > 1:
            destino = random.choice(nodos)
    
    print("\n" + "=" * 80)
    print("🏁 CARRERA LENTA: DIJKSTRA vs A*")
    print("=" * 80)
    print(f"📍 ORIGEN: {origen}")
    print(f"📍 DESTINO: {destino}")
    print(f"🐢 Velocidad: {velocidad*1000:.0f}ms por paso")
    print("🛣️  Prioridad: Autopistas > Vías principales > Residenciales")
    print("=" * 80)
    
    vis = VisualizadorGPU(G)
    
    cv2.namedWindow('DIJKSTRA', cv2.WINDOW_NORMAL)
    cv2.namedWindow('A*', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('DIJKSTRA', 960, 540)
    cv2.resizeWindow('A*', 960, 540)
    cv2.moveWindow('DIJKSTRA', 50, 50)
    cv2.moveWindow('A*', 1010, 50)
    
    dijkstra = AlgoritmoRapido(G, vis, origen, destino, "DIJKSTRA", velocidad)
    astar = AlgoritmoRapido(G, vis, origen, destino, "A*", velocidad)
    
    thread_d = dijkstra.iniciar()
    thread_a = astar.iniciar()
    
    finalizados = 0
    resultados = []
    ultima_img_d = None
    ultima_img_a = None
    tiempo_inicio = time.time()
    
    try:
        while finalizados < 2:
            # Dijkstra
            if not dijkstra.cola_estado.empty():
                msg = dijkstra.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_d = vis.dibujar_estado(msg[1], msg[2], dijkstra.camino, origen, destino)
                    t = time.time() - tiempo_inicio
                    info = f"DIJKSTRA | P:{dijkstra.pasos} V:{len(dijkstra.visitados)} T:{t:.1f}s"
                    cv2.putText(ultima_img_d, info, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                elif msg[0] == 'camino':
                    ultima_img_d = vis.dibujar_estado(dijkstra.visitados, dijkstra.frontera, msg[1], origen, destino)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
            
            # A*
            if not astar.cola_estado.empty():
                msg = astar.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_a = vis.dibujar_estado(msg[1], msg[2], astar.camino, origen, destino)
                    t = time.time() - tiempo_inicio
                    info = f"A* | P:{astar.pasos} V:{len(astar.visitados)} T:{t:.1f}s"
                    cv2.putText(ultima_img_a, info, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                    cv2.imshow('A*', ultima_img_a)
                elif msg[0] == 'camino':
                    ultima_img_a = vis.dibujar_estado(astar.visitados, astar.frontera, msg[1], origen, destino)
                    cv2.imshow('A*', ultima_img_a)
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                dijkstra.activo = False
                astar.activo = False
                break
            
            time.sleep(0.01)
    
    finally:
        if ultima_img_d is not None and ultima_img_a is not None and len(resultados) >= 2:
            res_d = next((r for r in resultados if r[0]=="DIJKSTRA"), ("DIJKSTRA",0,0,float('inf')))
            res_a = next((r for r in resultados if r[0]=="A*"), ("A*",0,0,float('inf')))
            vis.guardar_captura(ultima_img_d, ultima_img_a, res_d, res_a)
        
        cv2.destroyAllWindows()
    
    print("\n📊 RESULTADOS")
    for r in resultados:
        estado = "✅" if r[3] != float('inf') else "❌"
        print(f"{estado} {r[0]}: {r[1]:.2f}s | {r[2]} pasos | {r[3]:.0f}m")

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     CARRERA LENTA - A* vs DIJKSTRA                          ║
    ║                 LA PAZ, BOLIVIA                              ║
    ║     🐢 Velocidad ajustable para ver la exploración          ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    os.makedirs("data", exist_ok=True)
    archivo_mapa = "data/la_paz.graphml"
    
    if os.path.exists(archivo_mapa):
        print("📂 Cargando mapa guardado...")
        G = ox.load_graphml(archivo_mapa)
    else:
        print("🌍 Descargando mapa de La Paz...")
        G = ox.graph_from_place("La Paz, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo_mapa)
        print("💾 Mapa guardado")
    
    print(f"✅ Mapa: {len(G.nodes):,} nodos, {len(G.edges):,} calles")
    
    while True:
        print("\n" + "="*50)
        print("1. 🐢 MUY LENTO (0.1s por paso) - Para apreciar")
        print("2. 🐢 LENTO (0.05s por paso)")
        print("3. ⚡ NORMAL (0.01s por paso)")
        print("4. 🎯 RUTA PLAZA MURILLO → CALACOTO")
        print("5. 📸 VER CAPTURAS")
        print("6. 🚪 SALIR")
        print("="*50)
        
        opcion = input("👉 Opción: ").strip()
        
        if opcion == "1":
            carrera_gpu(G, velocidad=0.1)
        elif opcion == "2":
            carrera_gpu(G, velocidad=0.05)
        elif opcion == "3":
            carrera_gpu(G, velocidad=0.01)
        elif opcion == "4":
            try:
                o = ox.distance.nearest_nodes(G, -68.1336, -16.4958)
                d = ox.distance.nearest_nodes(G, -68.0704, -16.5389)
                print("\n⏱️  Elige velocidad:")
                print("1. Muy lenta (0.1s)")
                print("2. Lenta (0.05s)")
                print("3. Normal (0.01s)")
                v_op = input("👉 Velocidad: ").strip()
                vel = 0.05
                if v_op == "1":
                    vel = 0.1
                elif v_op == "2":
                    vel = 0.05
                elif v_op == "3":
                    vel = 0.01
                carrera_gpu(G, o, d, velocidad=vel)
            except Exception as e:
                print(f"❌ Error: {e}")
        elif opcion == "5":
            os.system('ls -lh capturas/ 2>/dev/null || echo "No hay capturas aún"')
        elif opcion == "6":
            print("\n👋 ¡Hasta luego!")
            break

if __name__ == "__main__":
    main()
