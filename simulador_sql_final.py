#!/usr/bin/env python3
"""
SIMULADOR CON CONEXIÓN DIRECTA A SQL SERVER EN AZURE
Versión con ODBC Driver 18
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
import pyodbc
import pandas as pd

# ============================================
# CONFIGURACIÓN DE BASE DE DATOS
# ============================================
class DatabaseManager:
    """Maneja la conexión y operaciones con SQL Server"""
    
    def __init__(self):
        self.server = "Jorgeserver.database.windows.net"
        self.database = "DPL"
        self.username = "Jmmc"
        self.password = "ChaosSoldier01"
        self.connection = None
        self.crear_tabla()
    
    def conectar(self):
        """Establece conexión con la base de datos"""
        try:
            # Intentar con ODBC Driver 18 primero
            connection_string = f"""
                DRIVER={{ODBC Driver 18 for SQL Server}};
                SERVER={self.server};
                DATABASE={self.database};
                UID={self.username};
                PWD={self.password};
                Encrypt=yes;
                TrustServerCertificate=no;
                ConnectionTimeout=30;
            """
            self.connection = pyodbc.connect(connection_string)
            print("✅ Conectado a SQL Server en Azure (ODBC Driver 18)")
            return True
        except Exception as e:
            try:
                # Intentar con ODBC Driver 17
                connection_string = f"""
                    DRIVER={{ODBC Driver 17 for SQL Server}};
                    SERVER={self.server};
                    DATABASE={self.database};
                    UID={self.username};
                    PWD={self.password}
                """
                self.connection = pyodbc.connect(connection_string)
                print("✅ Conectado a SQL Server en Azure (ODBC Driver 17)")
                return True
            except Exception as e2:
                print(f"❌ Error de conexión: {e2}")
                return False
    
    def crear_tabla(self):
        """Crea la tabla de simulaciones si no existe"""
        if not self.conectar():
            print("⚠️ No se pudo conectar a la base de datos")
            return
        
        try:
            cursor = self.connection.cursor()
            
            # Crear esquema pruebas si no existe
            cursor.execute("""
                IF NOT EXISTS (SELECT * FROM sys.schemas WHERE name = 'pruebas')
                BEGIN
                    EXEC('CREATE SCHEMA pruebas')
                END
            """)
            
            # Crear tabla de simulaciones
            cursor.execute("""
                IF NOT EXISTS (SELECT * FROM sys.tables WHERE name = 'simulaciones' AND schema_id = SCHEMA_ID('pruebas'))
                BEGIN
                    CREATE TABLE pruebas.simulaciones (
                        id INT IDENTITY(1,1) PRIMARY KEY,
                        fecha_hora DATETIME DEFAULT GETDATE(),
                        ciudad VARCHAR(50),
                        algoritmo VARCHAR(20),
                        origen_nodo BIGINT,
                        destino_nodo BIGINT,
                        exito BIT,
                        tiempo_segundos FLOAT,
                        iteraciones_pasos INT,
                        distancia_metros FLOAT,
                        distancia_km FLOAT,
                        nodos_visitados INT,
                        longitud_camino_nodos INT,
                        parametros_velocidad FLOAT
                    )
                END
            """)
            self.connection.commit()
            print("✅ Tabla pruebas.simulaciones creada/verificada")
            
        except Exception as e:
            print(f"❌ Error al crear tabla: {e}")
        finally:
            if cursor:
                cursor.close()
    
    def guardar_simulacion(self, datos):
        """Guarda una simulación en la base de datos"""
        if not self.connection:
            if not self.conectar():
                print("❌ No se pudo conectar para guardar")
                return False
        
        try:
            cursor = self.connection.cursor()
            
            query = """
                INSERT INTO pruebas.simulaciones 
                (ciudad, algoritmo, origen_nodo, destino_nodo, exito, 
                 tiempo_segundos, iteraciones_pasos, distancia_metros, 
                 distancia_km, nodos_visitados, longitud_camino_nodos, parametros_velocidad)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            cursor.execute(query, 
                datos['ciudad'],
                datos['algoritmo'],
                datos['origen_nodo'],
                datos['destino_nodo'],
                1 if datos['exito'] else 0,
                datos['tiempo_segundos'],
                datos['iteraciones_pasos'],
                datos['distancia_metros'],
                datos['distancia_km'],
                datos['nodos_visitados'],
                datos['longitud_camino_nodos'],
                datos.get('velocidad', 0.02)
            )
            self.connection.commit()
            print(f"  💾 Guardado en BD: {datos['ciudad']} - {datos['algoritmo']}")
            return True
            
        except Exception as e:
            print(f"❌ Error al guardar: {e}")
            return False
        finally:
            if cursor:
                cursor.close()
    
    def obtener_estadisticas(self):
        """Obtiene estadísticas de las simulaciones guardadas"""
        if not self.connection:
            if not self.conectar():
                return None
        
        try:
            cursor = self.connection.cursor()
            
            # Total de simulaciones
            cursor.execute("SELECT COUNT(*) FROM pruebas.simulaciones")
            total = cursor.fetchone()[0]
            
            # Por ciudad
            cursor.execute("""
                SELECT ciudad, COUNT(*) as total, 
                       AVG(tiempo_segundos) as tiempo_promedio,
                       AVG(distancia_km) as distancia_promedio
                FROM pruebas.simulaciones
                GROUP BY ciudad
            """)
            ciudades = cursor.fetchall()
            
            # Por algoritmo
            cursor.execute("""
                SELECT algoritmo, COUNT(*) as total,
                       AVG(tiempo_segundos) as tiempo_promedio,
                       AVG(iteraciones_pasos) as iteraciones_promedio
                FROM pruebas.simulaciones
                GROUP BY algoritmo
            """)
            algoritmos = cursor.fetchall()
            
            print("\n" + "="*60)
            print("📊 ESTADÍSTICAS DE SIMULACIONES")
            print("="*60)
            print(f"Total simulaciones: {total}")
            
            print("\n📈 Por ciudad:")
            for row in ciudades:
                print(f"  • {row[0]}: {row[1]} sims, {row[2]:.2f}s promedio, {row[3]:.2f}km promedio")
            
            print("\n📈 Por algoritmo:")
            for row in algoritmos:
                print(f"  • {row[0]}: {row[1]} sims, {row[2]:.2f}s promedio, {row[3]:.0f} iteraciones")
            print("="*60)
            
            cursor.close()
            return {'total': total, 'ciudades': ciudades, 'algoritmos': algoritmos}
            
        except Exception as e:
            print(f"❌ Error obteniendo estadísticas: {e}")
            return None

# ============================================
# CONFIGURACIÓN DE CIUDADES
# ============================================
CIUDADES = {
    'La Paz': {
        'coords': (-16.5, -68.15),
        'archivo': 'data/la_paz.graphml'
    },
    'Santa Cruz': {
        'coords': (-17.78, -63.18),
        'archivo': 'data/santa_cruz.graphml'
    },
    'Cochabamba': {
        'coords': (-17.38, -66.15),
        'archivo': 'data/cochabamba.graphml'
    }
}

ALGORITMOS = ['DIJKSTRA', 'A*', 'RRT']

# ============================================
# CLASE PARA SIMULACIONES
# ============================================
class Simulacion:
    def __init__(self, G, ciudad, algoritmo, origen, destino, velocidad=0.02):
        self.G = G
        self.ciudad = ciudad
        self.algoritmo = algoritmo
        self.origen = origen
        self.destino = destino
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
        self.exito = False
    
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

class AlgoritmoDijkstra(Simulacion):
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
                self.exito = True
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
                
                factor = self.obtener_factor_calle(u, v)
                nueva_dist = d + (peso * factor)
                
                if v not in dist or nueva_dist < dist[v]:
                    dist[v] = nueva_dist
                    prev[v] = u
                    heapq.heappush(pq, (nueva_dist, v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

class AlgoritmoAStar(Simulacion):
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
                self.exito = True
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
                
                factor = self.obtener_factor_calle(u, v)
                nuevo_g = g_score[u] + (peso * factor)
                
                if v not in g_score or nuevo_g < g_score[v]:
                    g_score[v] = nuevo_g
                    f_score[v] = nuevo_g + self.heuristica(v, self.destino)
                    prev[v] = u
                    heapq.heappush(pq, (f_score[v], v))
                    if v not in self.visitados:
                        self.frontera.add(v)
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

class AlgoritmoRRT(Simulacion):
    def __init__(self, G, ciudad, algoritmo, origen, destino, velocidad=0.02):
        super().__init__(G, ciudad, algoritmo, origen, destino, velocidad)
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
        if target not in self.posiciones:
            return self.origen
        tx, ty = self.posiciones[target]
        min_dist = float('inf')
        nearest = self.origen
        for node in self.nodos_rrt:
            if node in self.posiciones:
                nx, ny = self.posiciones[node]
                dist = (nx - tx)**2 + (ny - ty)**2
                if dist < min_dist:
                    min_dist = dist
                    nearest = node
        return nearest
    
    def steer(self, from_node, to_node):
        if from_node not in self.posiciones or to_node not in self.posiciones:
            return from_node
        fx, fy = self.posiciones[from_node]
        tx, ty = self.posiciones[to_node]
        dx, dy = tx - fx, ty - fy
        dist = np.sqrt(dx*dx + dy*dy)
        if dist < self.step_size:
            return to_node
        ratio = self.step_size / dist
        new_x = int(fx + dx * ratio)
        new_y = int(fy + dy * ratio)
        min_dist = float('inf')
        best_node = from_node
        for node, (nx, ny) in self.posiciones.items():
            d = (nx - new_x)**2 + (ny - new_y)**2
            if d < min_dist:
                min_dist = d
                best_node = node
        return best_node
    
    def ejecutar(self):
        self.tiempo_inicio = time.time()
        
        # Pre-calcular posiciones
        self.posiciones = {}
        for node, data in self.G.nodes(data=True):
            x = data['x']
            y = data['y']
            self.posiciones[node] = (x, y)
        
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
                    self.exito = True
                    self.finalizado = True
                    return
        
        self.tiempo_total = time.time() - self.tiempo_inicio
        self.finalizado = True

# ============================================
# FUNCIÓN PARA EJECUTAR SIMULACIÓN
# ============================================
def ejecutar_simulacion(ciudad, algoritmo, db_manager, velocidad=0.02):
    """Ejecuta una simulación y guarda en BD"""
    
    print(f"\n{'='*50}")
    print(f"🎮 Simulando: {ciudad} - {algoritmo}")
    print(f"{'='*50}")
    
    # Cargar mapa
    archivo = CIUDADES[ciudad]['archivo']
    if os.path.exists(archivo):
        G = ox.load_graphml(archivo)
    else:
        G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
        G = ox.convert.to_undirected(G)
        ox.save_graphml(G, archivo)
    
    # Elegir puntos aleatorios
    nodos = list(G.nodes)
    origen = random.choice(nodos)
    destino = random.choice(nodos)
    while destino == origen and len(nodos) > 1:
        destino = random.choice(nodos)
    
    print(f"  📍 Origen: {origen}")
    print(f"  📍 Destino: {destino}")
    
    # Crear algoritmo
    if algoritmo == 'DIJKSTRA':
        alg = AlgoritmoDijkstra(G, ciudad, algoritmo, origen, destino, velocidad)
    elif algoritmo == 'A*':
        alg = AlgoritmoAStar(G, ciudad, algoritmo, origen, destino, velocidad)
    else:
        alg = AlgoritmoRRT(G, ciudad, algoritmo, origen, destino, velocidad)
    
    # Ejecutar
    thread = Thread(target=alg.ejecutar)
    thread.daemon = True
    thread.start()
    
    # Esperar a que termine
    while not alg.finalizado:
        time.sleep(0.1)
    
    # Preparar datos para BD
    datos = {
        'ciudad': ciudad,
        'algoritmo': algoritmo,
        'origen_nodo': origen,
        'destino_nodo': destino,
        'exito': alg.exito,
        'tiempo_segundos': alg.tiempo_total,
        'iteraciones_pasos': alg.pasos,
        'distancia_metros': alg.distancia if alg.exito else 0,
        'distancia_km': alg.distancia / 1000 if alg.exito else 0,
        'nodos_visitados': alg.nodos_visitados_count,
        'longitud_camino_nodos': len(alg.camino) if alg.camino else 0,
        'velocidad': velocidad
    }
    
    # Guardar en BD
    db_manager.guardar_simulacion(datos)
    
    print(f"  ✅ Completado: {alg.tiempo_total:.2f}s, {alg.pasos} pasos")
    if alg.exito:
        print(f"  📏 Distancia: {alg.distancia/1000:.2f} km")
    
    return datos

# ============================================
# FUNCIÓN PRINCIPAL
# ============================================
def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     SIMULADOR CON BASE DE DATOS SQL SERVER                   ║
    ║     Guarda resultados directamente en DPL.pruebas.simulaciones║
    ║     La Paz | Santa Cruz | Cochabamba                         ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Crear carpetas
    os.makedirs("data", exist_ok=True)
    
    # Conectar a base de datos
    db_manager = DatabaseManager()
    
    # Verificar mapas
    print("🔍 Verificando mapas...")
    for ciudad, datos in CIUDADES.items():
        if not os.path.exists(datos['archivo']):
            print(f"📥 Descargando mapa de {ciudad}...")
            G = ox.graph_from_place(f"{ciudad}, Bolivia", network_type="drive")
            G = ox.convert.to_undirected(G)
            ox.save_graphml(G, datos['archivo'])
            print(f"✅ {ciudad} listo")
    
    # Configurar velocidad
    print("\n⚡ Velocidad de simulación:")
    print("1. Lenta (0.05s)")
    print("2. Normal (0.02s)")
    print("3. Rápida (0.01s)")
    
    opcion = input("👉 Opción: ").strip()
    velocidades = {'1': 0.05, '2': 0.02, '3': 0.01}
    velocidad = velocidades.get(opcion, 0.02)
    
    # Preguntar cuántas simulaciones por ciudad
    print("\n📊 ¿Cuántas simulaciones por ciudad?")
    print("(Ejemplo: 3 = 3 simulaciones para cada ciudad × 3 algoritmos = 9 total)")
    try:
        simulaciones_por_ciudad = int(input("👉 Número: ").strip())
    except:
        simulaciones_por_ciudad = 3
    
    print(f"\n🚀 Iniciando {simulaciones_por_ciudad * 3 * 3} simulaciones...")
    print("   (3 ciudades × 3 algoritmos × {} repeticiones)".format(simulaciones_por_ciudad))
    
    # Bucle infinito de simulaciones
    total_ejecutadas = 0
    
    while True:
        print("\n" + "="*60)
        print(f"🔄 CICLO DE SIMULACIONES #{total_ejecutadas // 9 + 1}")
        print("="*60)
        
        # Ejecutar simulaciones por cada ciudad y algoritmo
        for ciudad in CIUDADES.keys():
            for algoritmo in ALGORITMOS:
                for _ in range(simulaciones_por_ciudad):
                    ejecutar_simulacion(ciudad, algoritmo, db_manager, velocidad)
                    total_ejecutadas += 1
        
        # Mostrar estadísticas
        db_manager.obtener_estadisticas()
        
        print(f"\n✅ {total_ejecutadas} simulaciones completadas")
        print("\n🔄 ¿Continuar con otro ciclo? (s/n): ", end="")
        continuar = input().strip().lower()
        
        if continuar != 's':
            break
    
    print("\n👋 ¡Hasta luego!")

if __name__ == "__main__":
    main()
