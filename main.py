#!/usr/bin/env python3
"""
Comparación de algoritmos: A* vs Dijkstra en La Paz, Bolivia
VERSIÓN CON EJECUCIÓN SIMULTÁNEA
"""

import os
import random
import time
import matplotlib.pyplot as plt
import osmnx as ox
import heapq
import threading
from queue import Queue

# Configurar estilo oscuro
plt.style.use('dark_background')

class AlgoritmoAnimado:
    """Clase para manejar la animación de cada algoritmo"""
    def __init__(self, G, origen, destino, ax, nombre, color_exploracion='#ffff00'):
        self.G = G
        self.origen = origen
        self.destino = destino
        self.ax = ax
        self.nombre = nombre
        self.color_exploracion = color_exploracion
        
        # Colas para comunicación entre hilos
        self.cola_actualizaciones = Queue()
        self.cola_finalizado = Queue()
        
        # Datos del algoritmo
        self.visitados = set()
        self.frontiers = set()
        self.camino = None
        self.pasos = 0
        self.tiempo_inicio = None
        self.tiempo_total = 0
        self.distancia = float('inf')
        self.finalizado = False
        
        # Configurar visualización inicial
        self.configurar_visualizacion()
        
    def configurar_visualizacion(self):
        """Configura el gráfico inicial"""
        self.ax.clear()
        # Dibujar mapa base
        ox.plot_graph(self.G, ax=self.ax, node_size=0, edge_color='#333333', 
                      edge_linewidth=0.3, show=False, close=False)
        
        # Marcar origen y destino
        x_origen, y_origen = self.G.nodes[self.origen]['x'], self.G.nodes[self.origen]['y']
        self.ax.scatter(x_origen, y_origen, c='#00ff00', s=300, marker='o', 
                       edgecolors='white', linewidths=2, label='ORIGEN', zorder=10)
        
        x_destino, y_destino = self.G.nodes[self.destino]['x'], self.G.nodes[self.destino]['y']
        self.ax.scatter(x_destino, y_destino, c='#ff0000', s=300, marker='*', 
                       edgecolors='white', linewidths=2, label='DESTINO', zorder=10)
        
        self.ax.set_title(f"{self.nombre} - Iniciando...", color='white', fontsize=12)
        self.ax.legend(loc='upper right', fontsize=8)
        
    def heuristica(self, u, v):
        """Heurística para A*"""
        x1, y1 = self.G.nodes[u]['x'], self.G.nodes[u]['y']
        x2, y2 = self.G.nodes[v]['x'], self.G.nodes[v]['y']
        return ((x2 - x1)**2 + (y2 - y1)**2)**0.5 * 111000
    
    def ejecutar_dijkstra(self):
        """Ejecuta Dijkstra en un hilo"""
        self.tiempo_inicio = time.time()
        
        dist = {self.origen: 0}
        prev = {self.origen: None}
        pq = [(0, self.origen)]
        
        while pq and not self.finalizado:
            self.pasos += 1
            d, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
                
            self.visitados.add(u)
            
            # Actualizar visualización
            self.cola_actualizaciones.put(('visitar', u))
            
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
                self.cola_finalizado.put(True)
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
                    if v not in self.visitados and v not in self.frontiers:
                        self.frontiers.add(v)
                        self.cola_actualizaciones.put(('frontera', v))
        
        self.cola_finalizado.put(False)
    
    def ejecutar_astar(self):
        """Ejecuta A* en un hilo"""
        self.tiempo_inicio = time.time()
        
        g_score = {self.origen: 0}
        f_score = {self.origen: self.heuristica(self.origen, self.destino)}
        prev = {self.origen: None}
        pq = [(f_score[self.origen], self.origen)]
        
        while pq and not self.finalizado:
            self.pasos += 1
            f, u = heapq.heappop(pq)
            
            if u in self.visitados:
                continue
                
            self.visitados.add(u)
            self.cola_actualizaciones.put(('visitar', u))
            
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
                self.cola_finalizado.put(True)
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
                    if v not in self.visitados and v not in self.frontiers:
                        self.frontiers.add(v)
                        self.cola_actualizaciones.put(('frontera', v))
        
        self.cola_finalizado.put(False)
    
    def iniciar(self):
        """Inicia el algoritmo en un hilo"""
        if self.nombre == "DIJKSTRA":
            thread = threading.Thread(target=self.ejecutar_dijkstra)
        else:
            thread = threading.Thread(target=self.ejecutar_astar)
        thread.daemon = True
        thread.start()
        return thread

def comparar_simultaneo(G, origen=None, destino=None, pausa=0.02):
    """Compara Dijkstra y A* SIMULTÁNEAMENTE"""
    
    if origen is None or destino is None:
        nodos = list(G.nodes)
        origen = random.choice(nodos)
        destino = random.choice(nodos)
        while destino == origen and len(nodos) > 1:
            destino = random.choice(nodos)
    
    print("\n" + "=" * 80)
    print("🎯 COMPARACIÓN SIMULTÁNEA EN TIEMPO REAL")
    print("=" * 80)
    print(f"📍 ORIGEN:  {origen}  🟢")
    print(f"📍 DESTINO: {destino}  🔴")
    print(f"⏱️  Velocidad: {pausa*1000:.0f}ms por paso")
    print("=" * 80)
    print("🟢 Verde = ORIGEN | 🔴 Rojo = DESTINO | 🟡 Amarillo = Explorando")
    print("⚪ Blanco = Camino encontrado")
    print("=" * 80)
    
    # Crear figura con dos subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    fig.patch.set_facecolor('black')
    fig.suptitle(f"COMPARACIÓN EN VIVO: Dijkstra (izquierda) vs A* (derecha)\n"
                 f"Ambos buscando la misma ruta SIMULTÁNEAMENTE", 
                 color='white', fontsize=14)
    
    # Crear instancias de los algoritmos
    dijkstra = AlgoritmoAnimado(G, origen, destino, ax1, "DIJKSTRA")
    astar = AlgoritmoAnimado(G, origen, destino, ax2, "A*")
    
    # Iniciar ambos algoritmos en hilos separados
    thread_d = dijkstra.iniciar()
    thread_a = astar.iniciar()
    
    # Variables para el estado de finalización
    finalizado_d = False
    finalizado_a = False
    tiempo_inicio = time.time()
    
    # Bucle de animación
    while not (finalizado_d and finalizado_a):
        # Procesar actualizaciones de Dijkstra
        while not dijkstra.cola_actualizaciones.empty():
            tipo, nodo = dijkstra.cola_actualizaciones.get()
            if tipo == 'visitar' and nodo != origen:
                x, y = G.nodes[nodo]['x'], G.nodes[nodo]['y']
                ax1.scatter(x, y, c='#00aa00', s=5, alpha=0.5)
            elif tipo == 'frontera' and nodo != destino:
                x, y = G.nodes[nodo]['x'], G.nodes[nodo]['y']
                ax1.scatter(x, y, c='#ffff00', s=15, alpha=0.8)
        
        # Procesar actualizaciones de A*
        while not astar.cola_actualizaciones.empty():
            tipo, nodo = astar.cola_actualizaciones.get()
            if tipo == 'visitar' and nodo != origen:
                x, y = G.nodes[nodo]['x'], G.nodes[nodo]['y']
                ax2.scatter(x, y, c='#00aa00', s=5, alpha=0.5)
            elif tipo == 'frontera' and nodo != destino:
                x, y = G.nodes[nodo]['x'], G.nodes[nodo]['y']
                ax2.scatter(x, y, c='#ffff00', s=15, alpha=0.8)
        
        # Re-marcar origen y destino
        for ax in [ax1, ax2]:
            xo, yo = G.nodes[origen]['x'], G.nodes[origen]['y']
            ax.scatter(xo, yo, c='#00ff00', s=300, marker='o', 
                      edgecolors='white', linewidths=2, zorder=10)
            xd, yd = G.nodes[destino]['x'], G.nodes[destino]['y']
            ax.scatter(xd, yd, c='#ff0000', s=300, marker='*', 
                      edgecolors='white', linewidths=2, zorder=10)
        
        # Actualizar títulos con estadísticas en vivo
        tiempo_actual = time.time() - tiempo_inicio
        ax1.set_title(f"DIJKSTRA - Pasos: {dijkstra.pasos} | Visitados: {len(dijkstra.visitados)}\n"
                     f"Tiempo: {tiempo_actual:.2f}s{' ✅ FIN' if dijkstra.camino else ''}", 
                     color='white', fontsize=10)
        ax2.set_title(f"A* - Pasos: {astar.pasos} | Visitados: {len(astar.visitados)}\n"
                     f"Tiempo: {tiempo_actual:.2f}s{' ✅ FIN' if astar.camino else ''}", 
                     color='white', fontsize=10)
        
        # Verificar si algún algoritmo ya encontró el destino
        if not finalizado_d and not dijkstra.cola_finalizado.empty():
            finalizado_d = dijkstra.cola_finalizado.get()
            if dijkstra.camino:
                # Dibujar camino de Dijkstra
                for i in range(len(dijkstra.camino)-1):
                    u = dijkstra.camino[i]
                    v = dijkstra.camino[i+1]
                    try:
                        x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
                        x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
                        ax1.plot([x1, x2], [y1, y2], color='white', linewidth=4, alpha=1.0, zorder=5)
                    except:
                        pass
        
        if not finalizado_a and not astar.cola_finalizado.empty():
            finalizado_a = astar.cola_finalizado.get()
            if astar.camino:
                # Dibujar camino de A*
                for i in range(len(astar.camino)-1):
                    u = astar.camino[i]
                    v = astar.camino[i+1]
                    try:
                        x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
                        x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
                        ax2.plot([x1, x2], [y1, y2], color='white', linewidth=4, alpha=1.0, zorder=5)
                    except:
                        pass
        
        plt.pause(pausa)
        fig.canvas.draw()
    
    # Mostrar resultados finales
    print("\n" + "=" * 80)
    print("📊 RESULTADOS FINALES - CARRERA DE ALGORITMOS")
    print("=" * 80)
    print(f"{'Algoritmo':<10} {'Pasos':<10} {'Tiempo (s)':<12} {'Distancia (m)':<15} {'Estado':<10}")
    print("-" * 80)
    
    if dijkstra.camino:
        print(f"{'Dijkstra':<10} {dijkstra.pasos:<10} {dijkstra.tiempo_total:<12.3f} {dijkstra.distancia:<15.1f} {'✅':<10}")
    else:
        print(f"{'Dijkstra':<10} {dijkstra.pasos:<10} {dijkstra.tiempo_total:<12.3f} {'N/A':<15} {'❌':<10}")
    
    if astar.camino:
        print(f"{'A*':<10} {astar.pasos:<10} {astar.tiempo_total:<12.3f} {astar.distancia:<15.1f} {'✅':<10}")
    else:
        print(f"{'A*':<10} {astar.pasos:<10} {astar.tiempo_total:<12.3f} {'N/A':<15} {'❌':<10}")
    
    print("=" * 80)
    
    # Determinar ganador
    if dijkstra.camino and astar.camino:
        if dijkstra.tiempo_total < astar.tiempo_total:
            print("\n🏆 GANADOR POR VELOCIDAD: DIJKSTRA")
        else:
            print("\n🏆 GANADOR POR VELOCIDAD: A*")
        
        if len(dijkstra.camino) < len(astar.camino):
            print("📏 Camino más corto: DIJKSTRA")
        else:
            print("📏 Camino más corto: A*")
    
    plt.pause(2)
    plt.show()
    
    input("\nPresiona Enter para continuar...")

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     CARRERA DE ALGORITMOS: A* vs DIJKSTRA                   ║
    ║                 LA PAZ, BOLIVIA                              ║
    ║     🏁 AMBOS ALGORITMOS CORRIENDO SIMULTÁNEAMENTE          ║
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
        print("🌍 Descargando mapa de La Paz (primera vez, puede tomar varios minutos)...")
        G = ox.graph_from_place("La Paz, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo_mapa)
        print("💾 Mapa guardado")
    
    print(f"✅ Mapa listo: {len(G.nodes):,} nodos, {len(G.edges):,} calles")
    
    while True:
        print("\n" + "=" * 50)
        print("📋 MENÚ PRINCIPAL")
        print("=" * 50)
        print("1. 🏁 CARRERA SIMULTÁNEA (ambos a la vez)")
        print("2. 🎯 Ruta específica (Plaza Murillo → Calacoto)")
        print("3. ⚙️  Ajustar velocidad")
        print("4. 🗺️  Info del mapa")
        print("5. 🚪 Salir")
        
        opcion = input("\n👉 Opción: ").strip()
        
        if opcion == "1":
            comparar_simultaneo(G, pausa=0.02)
            
        elif opcion == "2":
            try:
                # Plaza Murillo (centro)
                origen_coords = (-16.4958, -68.1336)
                # Calacoto (zona sur)
                destino_coords = (-16.5389, -68.0704)
                
                print("\n📍 Buscando nodos cercanos...")
                origen = ox.distance.nearest_nodes(G, origen_coords[1], origen_coords[0])
                destino = ox.distance.nearest_nodes(G, destino_coords[1], destino_coords[0])
                
                print(f"   Plaza Murillo (🟢) → Nodo: {origen}")
                print(f"   Calacoto (🔴) → Nodo: {destino}")
                
                velocidad = input("Velocidad (1=normal, 2=rápida, 3=muy rápida): ").strip()
                if velocidad == "1":
                    pausa = 0.05
                elif velocidad == "2":
                    pausa = 0.02
                else:
                    pausa = 0.005
                
                comparar_simultaneo(G, origen, destino, pausa)
            except Exception as e:
                print(f"❌ Error: {e}")
            
        elif opcion == "3":
            try:
                vel = float(input("Velocidad en segundos (0.001=muy rápida, 0.1=lenta): "))
                comparar_simultaneo(G, pausa=vel)
            except:
                print("❌ Valor inválido")
            
        elif opcion == "4":
            print(f"\n📍 LA PAZ, BOLIVIA")
            print(f"   Nodos: {len(G.nodes):,}")
            print(f"   Calles: {len(G.edges):,}")
            
            long_total = sum(data.get('length', 0) for u, v, data in G.edges(data=True))
            print(f"   Longitud total: {long_total/1000:.1f} km")
            
        elif opcion == "5":
            print("\n👋 ¡Hasta luego!")
            break
            
        else:
            print("❌ Opción no válida")

if __name__ == "__main__":
    main()
