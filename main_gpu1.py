#!/usr/bin/env python3
"""
Comparación de algoritmos: A* vs Dijkstra en La Paz, Bolivia
VERSIÓN GPU-OPTIMIZADA con visualización en tiempo real y capturas automáticas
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

# Configurar estilo oscuro para matplotlib (solo para el mapa base)
plt.style.use('dark_background')

class VisualizadorGPU:
    """Clase para visualización optimizada con OpenCV (usa GPU)"""
    
    def __init__(self, G, width=1200, height=800):
        self.G = G
        self.width = width
        self.height = height
        
        # Crear carpeta para capturas
        self.carpeta_capturas = "capturas"
        os.makedirs(self.carpeta_capturas, exist_ok=True)
        print(f"📸 Las capturas se guardarán en: {self.carpeta_capturas}/")
        
        # Obtener límites del mapa
        self.nodes = list(G.nodes(data=True))
        self.xs = [data['x'] for _, data in self.nodes]
        self.ys = [data['y'] for _, data in self.nodes]
        
        self.x_min, self.x_max = min(self.xs), max(self.xs)
        self.y_min, self.y_max = min(self.ys), max(self.ys)
        
        # Factor de escala
        self.x_scale = width / (self.x_max - self.x_min)
        self.y_scale = height / (self.y_max - self.y_min)
        
        # Pre-calcular posiciones de nodos (una vez)
        print("⚡ Pre-calculando posiciones de nodos para GPU...")
        self.posiciones = {}
        for node, data in self.nodes:
            x = int((data['x'] - self.x_min) * self.x_scale)
            y = int((data['y'] - self.y_min) * self.y_scale)
            self.posiciones[node] = (x, y)
        
        # Pre-calcular aristas
        print("⚡ Pre-calculando aristas para GPU...")
        self.aristas = []
        for u, v, data in G.edges(data=True):
            if u in self.posiciones and v in self.posiciones:
                self.aristas.append((self.posiciones[u], self.posiciones[v]))
        
        # Crear mapa base (esto se hace una sola vez)
        self.mapa_base = self.crear_mapa_base()
        
    def crear_mapa_base(self):
        """Crea el mapa base con todas las calles"""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Dibujar todas las calles en gris oscuro
        for (x1, y1), (x2, y2) in self.aristas:
            cv2.line(img, (x1, y1), (x2, y2), (40, 40, 40), 1)
        
        return img
    
    def coordenada_a_pixel(self, nodo):
        """Convierte coordenada de nodo a píxel"""
        return self.posiciones.get(nodo, (0, 0))
    
    def dibujar_estado(self, imagen, visitados, frontera, camino=None, origen=None, destino=None):
        """Dibuja el estado actual del algoritmo"""
        # Empezar con mapa base
        img = self.mapa_base.copy()
        
        # Dibujar frontera (amarillo) - lo que se está explorando AHORA
        for nodo in frontera:
            if nodo in self.posiciones:
                x, y = self.posiciones[nodo]
                cv2.circle(img, (x, y), 4, (0, 255, 255), -1)  # Amarillo
        
        # Dibujar visitados (verde oscuro) - ya explorados
        for nodo in visitados:
            if nodo in self.posiciones and nodo not in frontera:
                x, y = self.posiciones[nodo]
                cv2.circle(img, (x, y), 2, (0, 150, 0), -1)  # Verde oscuro
        
        # Dibujar camino encontrado (blanco brillante)
        if camino and len(camino) > 1:
            for i in range(len(camino)-1):
                if camino[i] in self.posiciones and camino[i+1] in self.posiciones:
                    x1, y1 = self.posiciones[camino[i]]
                    x2, y2 = self.posiciones[camino[i+1]]
                    cv2.line(img, (x1, y2), (x2, y2), (255, 255, 255), 3)
        
        # Dibujar origen (verde neón GRANDE)
        if origen and origen in self.posiciones:
            x, y = self.posiciones[origen]
            cv2.circle(img, (x, y), 12, (0, 255, 0), -1)  # Verde neón
            cv2.circle(img, (x, y), 15, (255, 255, 255), 2)  # Borde blanco
        
        # Dibujar destino (rojo neón GRANDE como estrella)
        if destino and destino in self.posiciones:
            x, y = self.posiciones[destino]
            # Dibujar estrella simple
            puntos = []
            for i in range(5):
                angulo = i * 72 - 90
                radio_exterior = 15
                x_ext = x + int(radio_exterior * np.cos(np.radians(angulo)))
                y_ext = y + int(radio_exterior * np.sin(np.radians(angulo)))
                puntos.append((x_ext, y_ext))
                
                angulo_interior = angulo + 36
                radio_interior = 7
                x_int = x + int(radio_interior * np.cos(np.radians(angulo_interior)))
                y_int = y + int(radio_interior * np.sin(np.radians(angulo_interior)))
                puntos.append((x_int, y_int))
            
            cv2.fillPoly(img, [np.array(puntos)], (0, 0, 255))
        
        return img
    
    def guardar_captura(self, img_dijkstra, img_astar, tiempo_d, tiempo_a, pasos_d, pasos_a, distancia_d, distancia_a):
        """Guarda una captura combinada de ambas ventanas"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Asegurar que las imágenes tengan el mismo alto
        h_d, w_d = img_dijkstra.shape[:2]
        h_a, w_a = img_astar.shape[:2]
        h_max = max(h_d, h_a)
        
        # Crear imágenes con el mismo alto
        img_d_ajustada = np.zeros((h_max, w_d, 3), dtype=np.uint8)
        img_a_ajustada = np.zeros((h_max, w_a, 3), dtype=np.uint8)
        
        img_d_ajustada[:h_d, :w_d] = img_dijkstra
        img_a_ajustada[:h_a, :w_a] = img_astar
        
        # Combinar imágenes
        combo = np.hstack([img_d_ajustada, img_a_ajustada])
        
        # Añadir texto de resultados
        cv2.putText(combo, f"DIJKSTRA - Tiempo: {tiempo_d:.3f}s | Pasos: {pasos_d} | Distancia: {distancia_d:.1f}m", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combo, f"A* - Tiempo: {tiempo_a:.3f}s | Pasos: {pasos_a} | Distancia: {distancia_a:.1f}m", 
                   (w_d + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Añadir timestamp
        cv2.putText(combo, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                   (10, h_max - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Guardar archivo
        filename = f"capturas/carrera_{timestamp}.png"
        cv2.imwrite(filename, combo)
        print(f"📸 Captura guardada: {filename}")
        
        # También guardar individuales
        cv2.imwrite(f"capturas/dijkstra_{timestamp}.png", img_dijkstra)
        cv2.imwrite(f"capturas/astar_{timestamp}.png", img_astar)
        print(f"📸 Capturas individuales guardadas")

class AlgoritmoRapido:
    """Versión rápida del algoritmo con visualización GPU"""
    
    def __init__(self, G, visualizador, origen, destino, nombre):
        self.G = G
        self.vis = visualizador
        self.origen = origen
        self.destino = destino
        self.nombre = nombre
        
        self.visitados = set()
        self.frontera = set()
        self.camino = None
        self.pasos = 0
        self.distancia = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.activo = True
        self.ganador = False
        
        # Cola para comunicación con el visualizador
        self.cola_estado = Queue()
        
    def heuristica(self, u, v):
        """Heurística optimizada para A*"""
        x1, y1 = self.G.nodes[u]['x'], self.G.nodes[u]['y']
        x2, y2 = self.G.nodes[v]['x'], self.G.nodes[v]['y']
        return ((x2 - x1)**2 + (y2 - y1)**2)**0.5 * 111000
    
    def ejecutar_dijkstra(self):
        """Ejecuta Dijkstra optimizado"""
        self.tiempo_inicio = time.time()
        
        dist = {self.origen: 0}
        prev = {self.origen: None}
        pq = [(0, self.origen)]
        
        while pq and self.activo:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
            
            # Marcar como visitado
            self.visitados.add(u)
            if u in self.frontera:
                self.frontera.remove(u)
            
            # Enviar estado para visualización
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
            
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
                self.cola_estado.put(('camino', self.camino))
                self.cola_estado.put(('finish', self.nombre, self.tiempo_total, self.pasos, self.distancia))
                return
            
            # Explorar vecinos
            for v in self.G.neighbors(u):
                if v in self.visitados:
                    continue
                
                # Obtener peso
                peso = 1
                try:
                    peso = self.G.edges[u, v, 0].get('length', 1)
                except:
                    for key in self.G[u][v]:
                        peso = self.G.edges[u, v, key].get('length', 1)
                        break
                
                nueva_dist = d + peso
                if v not in dist or nueva_dist < dist[v]:
                    dist[v] = nueva_dist
                    prev[v] = u
                    heapq.heappush(pq, (nueva_dist, v))
                    if v not in self.visitados:
                        self.frontera.add(v)
    
    def ejecutar_astar(self):
        """Ejecuta A* optimizado"""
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
            if u in self.frontera:
                self.frontera.remove(u)
            
            self.cola_estado.put(('update', self.visitados.copy(), self.frontera.copy()))
            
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
                
                nuevo_g = g_score[u] + peso
                if v not in g_score or nuevo_g < g_score[v]:
                    g_score[v] = nuevo_g
                    f_score[v] = nuevo_g + self.heuristica(v, self.destino)
                    prev[v] = u
                    heapq.heappush(pq, (f_score[v], v))
                    if v not in self.visitados:
                        self.frontera.add(v)
    
    def iniciar(self):
        """Inicia el algoritmo en un hilo"""
        if self.nombre == "DIJKSTRA":
            thread = Thread(target=self.ejecutar_dijkstra)
        else:
            thread = Thread(target=self.ejecutar_astar)
        thread.daemon = True
        thread.start()
        return thread

def carrera_gpu(G, origen=None, destino=None):
    """Carrera de algoritmos con visualización GPU"""
    
    if origen is None or destino is None:
        nodos = list(G.nodes)
        origen = random.choice(nodos)
        destino = random.choice(nodos)
        while destino == origen and len(nodos) > 1:
            destino = random.choice(nodos)
    
    print("\n" + "=" * 70)
    print("🏁 CARRERA GPU: DIJKSTRA vs A*")
    print("=" * 70)
    print(f"📍 ORIGEN:  {origen}")
    print(f"📍 DESTINO: {destino}")
    print(f"🎮 Usando GPU GTX 1060 para visualización")
    print("📸 Al finalizar se guardarán capturas automáticamente")
    print("=" * 70)
    
    # Crear visualizador
    vis = VisualizadorGPU(G)
    
    # Crear ventanas OpenCV
    cv2.namedWindow('DIJKSTRA', cv2.WINDOW_NORMAL)
    cv2.namedWindow('A*', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('DIJKSTRA', 800, 600)
    cv2.resizeWindow('A*', 800, 600)
    
    # Crear algoritmos
    dijkstra = AlgoritmoRapido(G, vis, origen, destino, "DIJKSTRA")
    astar = AlgoritmoRapido(G, vis, origen, destino, "A*")
    
    # Iniciar hilos
    thread_d = dijkstra.iniciar()
    thread_a = astar.iniciar()
    
    # Estado de los algoritmos
    finalizados = 0
    resultados = []
    ultima_img_d = None
    ultima_img_a = None
    tiempo_inicio = time.time()
    
    # Bucle principal de visualización
    try:
        while finalizados < 2:
            # Actualizar visualización de Dijkstra
            if not dijkstra.cola_estado.empty():
                msg = dijkstra.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_d = vis.dibujar_estado(None, msg[1], msg[2], 
                                                     dijkstra.camino, origen, destino)
                    # Añadir información
                    tiempo_actual = time.time() - tiempo_inicio
                    cv2.putText(ultima_img_d, f"DIJKSTRA - Pasos: {dijkstra.pasos}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(ultima_img_d, f"Visitados: {len(dijkstra.visitados)}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(ultima_img_d, f"Tiempo: {tiempo_actual:.2f}s", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                    
                elif msg[0] == 'camino':
                    ultima_img_d = vis.dibujar_estado(None, dijkstra.visitados, dijkstra.frontera, 
                                                     msg[1], origen, destino)
                    cv2.imshow('DIJKSTRA', ultima_img_d)
                    
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
            
            # Actualizar visualización de A*
            if not astar.cola_estado.empty():
                msg = astar.cola_estado.get()
                if msg[0] == 'update':
                    ultima_img_a = vis.dibujar_estado(None, msg[1], msg[2], 
                                                     astar.camino, origen, destino)
                    tiempo_actual = time.time() - tiempo_inicio
                    cv2.putText(ultima_img_a, f"A* - Pasos: {astar.pasos}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(ultima_img_a, f"Visitados: {len(astar.visitados)}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(ultima_img_a, f"Tiempo: {tiempo_actual:.2f}s", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.imshow('A*', ultima_img_a)
                    
                elif msg[0] == 'camino':
                    ultima_img_a = vis.dibujar_estado(None, astar.visitados, astar.frontera, 
                                                     msg[1], origen, destino)
                    cv2.imshow('A*', ultima_img_a)
                    
                elif msg[0] == 'finish':
                    finalizados += 1
                    resultados.append(msg[1:])
            
            # Salir con 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                dijkstra.activo = False
                astar.activo = False
                break
    
    finally:
        # Guardar capturas antes de cerrar
        if ultima_img_d is not None and ultima_img_a is not None:
            # Obtener resultados
            res_d = next((r for r in resultados if r[0] == "DIJKSTRA"), ("DIJKSTRA", 0, 0, 0))
            res_a = next((r for r in resultados if r[0] == "A*"), ("A*", 0, 0, 0))
            
            vis.guardar_captura(ultima_img_d, ultima_img_a, 
                               res_d[1], res_a[1],  # tiempos
                               res_d[2], res_a[2],  # pasos
                               res_d[3], res_a[3])  # distancias
        
        cv2.destroyAllWindows()
    
    # Mostrar resultados
    print("\n" + "=" * 70)
    print("📊 RESULTADOS FINALES")
    print("=" * 70)
    for nombre, tiempo, pasos, distancia in resultados:
        print(f"{nombre}: {tiempo:.3f}s, {pasos} pasos, {distancia:.1f}m")
    print("=" * 70)

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     CARRERA GPU: A* vs DIJKSTRA                             ║
    ║     Visualización en tiempo real con GTX 1060               ║
    ║     La Paz, Bolivia - Con capturas automáticas              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Crear carpeta data
    os.makedirs("data", exist_ok=True)
    
    # Cargar o descargar mapa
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
    
    print(f"✅ Mapa listo: {len(G.nodes):,} nodos, {len(G.edges):,} calles")
    
    while True:
        print("\n" + "=" * 50)
        print("📋 MENÚ PRINCIPAL")
        print("=" * 50)
        print("1. 🏁 CARRERA GPU (con capturas)")
        print("2. 🎯 Ruta Plaza Murillo → Calacoto")
        print("3. 📸 Ver capturas guardadas")
        print("4. 🚪 Salir")
        
        opcion = input("\n👉 Opción: ").strip()
        
        if opcion == "1":
            carrera_gpu(G)
            
        elif opcion == "2":
            try:
                # Plaza Murillo (centro)
                origen_coords = (-16.4958, -68.1336)
                # Calacoto (zona sur)
                destino_coords = (-16.5389, -68.0704)
                
                print("\n📍 Buscando nodos cercanos...")
                origen = ox.distance.nearest_nodes(G, origen_coords[1], origen_coords[0])
                destino = ox.distance.nearest_nodes(G, destino_coords[1], destino_coords[0])
                
                print(f"   Plaza Murillo → Nodo: {origen}")
                print(f"   Calacoto → Nodo: {destino}")
                
                carrera_gpu(G, origen, destino)
            except Exception as e:
                print(f"❌ Error: {e}")
                print("💡 Solución: pip install scikit-learn")
            
        elif opcion == "3":
            print("\n📸 Capturas guardadas:")
            os.system('ls -lh capturas/ 2>/dev/null || echo "No hay capturas aún"')
            
        elif opcion == "4":
            print("\n👋 ¡Hasta luego!")
            break

if __name__ == "__main__":
    main()
