import numpy as np
import random
import networkx as nx
import matplotlib.pyplot as plt
from ortools.linear_solver import pywraplp
from itertools import combinations

# ===================== LER LISTA DE ARESTAS =====================
def ler_lista_arestas(lista_arestas, graus_maximos):
    """
    Converte a lista de tuplas em estrutura de dados compatível com o solver.
    - lista_arestas: lista de tuplas (u, v, peso)
    - graus_maximos: dict {vertice_central: grau_maximo}
    """
    arestas = []
    arestasEntreCentrais = set()
    
    numero_vertices = 0
    for (u, v, w) in lista_arestas:
        arestas.append((u, v, w))
        arestas.append((v, u, w))
        numero_vertices = max(numero_vertices, u, v)
        
        if u in graus_maximos and v in graus_maximos:
            arestasEntreCentrais.add((u, v))
    
    numero_vertices_centrais = len(graus_maximos)
    numero_arestas = len(lista_arestas)
    
    return numero_vertices, numero_vertices_centrais, numero_arestas, graus_maximos, arestas, arestasEntreCentrais

# ===================== FORMULAÇÃO I =====================
def contruir_formulacao(numero_vertices, numero_vertices_centrais, numero_arestas, graus_maximos, arestas, arestasEntreCentrais):
    solver = pywraplp.Solver.CreateSolver('SCIP')
    solver.SetTimeLimit(1800 * 1000)
    
    x = {}
    for (u, v, _) in arestas:
        x[u, v] = solver.IntVar(0, 1, 'x_{}_{}'.format(u, v))
    
    # Função objetivo
    solver.Minimize(solver.Sum(x[u, v] * w for (u, v, w) in arestas))
    
    # Restrição 1: subgrafo das centrais tem |C|-1 arestas
    solver.Add(solver.Sum(x[u, v] for (u, v) in arestasEntreCentrais) == len(graus_maximos) - 1)
    
    # Restrição 2: ciclos em subconjuntos de centrais
    centrais = list(graus_maximos.keys())
    for k in range(2, len(centrais) + 1):
        for subconjunto in combinations(centrais, k):
            arestas_sub = [(u, v) for (u, v) in arestasEntreCentrais if u in subconjunto and v in subconjunto]
            solver.Add(solver.Sum(x[u, v] for (u, v) in arestas_sub) <= k - 1)
    
    # Restrição 3: grau mínimo das centrais
    for i in graus_maximos:
        solver.Add(solver.Sum(x[u, v] for (u, v, _) in arestas if i == u or i == v) >= graus_maximos[i])
    
    # Restrição 4: cada terminal ligado a uma central
    for t in range(1, numero_vertices + 1):
        if t not in graus_maximos:  # é terminal
            arestas_conectadas = [(u, v) for (u, v, _) in arestas if v == t and u in graus_maximos]
            solver.Add(solver.Sum(x[u, v] for (u, v) in arestas_conectadas) == 1)
    
    return solver, x

# ===================== FORMULAÇÃO II =====================
def construir_segunda_formulacao(numero_vertices, numero_vertices_centrais, graus_maximos, arestas, raiz):
    nos_centrais = [i for i in graus_maximos.keys()]
    nos_centrais.remove(raiz)
    
    solver = pywraplp.Solver.CreateSolver('SCIP')
    solver.SetTimeLimit(1800 * 1000)
    if not solver:
        raise Exception("Solver not created")
    
    y = {}
    for (u, v, _) in arestas:
        y[u, v] = solver.IntVar(0, 1, f'y_{u}_{v}')
    
    solver.Minimize(solver.Sum(y[u, v] * w for (u, v, w) in arestas))
    
    u_label = {}
    for i in range(1, numero_vertices + 1):
        if i == raiz:
            u_label[i] = solver.IntVar(0, 0, f'u_{i}')
        elif i in nos_centrais:
            u_label[i] = solver.IntVar(1, numero_vertices_centrais - 1, f'u_{i}')
        else:
            u_label[i] = solver.IntVar(1, numero_vertices, f'u_{i}')
    
    # Restrição 9 (Evitar ciclos)
    for (i, j, w) in arestas:
        if j != raiz:
            solver.Add(u_label[i] - u_label[j] + numero_vertices_centrais * y[i, j] <= numero_vertices_centrais - 1)
    
    # Restrição 6: cada nó não-raiz recebe exatamente uma aresta de entrada
    for j in range(1, numero_vertices + 1):
        if j != raiz:
            arestas_entrada = [(i, j, w) for (i, j2, w) in arestas if j2 == j]
            solver.Add(sum(y[i, j] for (i, j2, w) in arestas_entrada) == 1)
    
    # Restrição 7: grau mínimo das centrais exceto raiz
    for i in nos_centrais:
        arestas_saida = [(i2, j, w) for (i2, j, w) in arestas if i2 == i]
        solver.Add(sum(y[i, j] for (i, j, w) in arestas_saida) >= graus_maximos[i] - 1)
    
    # Restrição 8: grau mínimo da raiz
    solver.Add(sum(y[i, j] for (i, j, w) in arestas if i == raiz) >= graus_maximos[raiz])
    
    return solver, y, u_label

# ===================== DESENHO =====================
def desenhar_grafo(solucao, arestas):
    G = nx.DiGraph()
    for (u, v, _) in arestas:
        if solucao[u, v].solution_value() == 1:
            G.add_edge(u, v)
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=700, font_weight='bold', edge_color='gray', arrows=True)
    plt.show()

# ===================== EXEMPLO DE USO =====================
if __name__ == "__main__":
    # Defina manualmente os graus máximos das centrais
    graus_maximos = {0: 3, 1: 3, 2: 3, 3:3, 4:3, 5:3, 6:3, 7:3, 8:3, 9:3}  # Exemplo

    lista_arestas = [
        (0,1,231),(0,2,172),(0,3,329),(0,4,201),(0,5,246),(0,6,418),(0,7,190),(0,8,324),
        (0,9,338),(0,10,33),(0,11,315),(0,12,148),(0,13,192),(0,14,260),(0,15,215),(0,16,299),
        (0,17,157),(0,18,142),(0,19,372),(0,20,293),(0,21,294),(0,22,368),(0,23,304),(0,24,415),
        (0,25,196),(1,2,80),(1,3,297),(1,4,256),(1,5,289),(1,6,289),(1,7,334),(1,8,289),(1,9,209),
        (1,10,198),(1,11,85),(1,12,266),(1,13,415),(1,14,156),(1,15,307),(1,16,406),(1,17,266),
        (1,18,348),(1,19,199),(1,20,499),(1,21,520),(1,22,292),(1,23,394),(1,24,283),(1,25,354),
        (2,3,242),(2,4,260),(2,5,216),(2,6,274),(2,7,314),(2,8,234),(2,9,189),(2,10,141),(2,11,150),
        (2,12,249),(2,13,344),(2,14,117),(2,15,303),(2,16,327),(2,17,252),(2,18,305),(2,19,207),
        (2,20,422),(2,21,449),(2,22,252),(2,23,317),(2,24,269),(2,25,330),(3,4,490),(3,5,107),
        (3,6,153),(3,7,516),(3,8,8),(3,9,136),(3,10,318),(3,11,308),(3,12,461),(3,13,398),
        (3,14,141),(3,15,524),(3,16,206),(3,17,467),(3,18,467),(3,19,204),(3,20,413),(3,21,487),
        (3,22,64),(3,23,179),(3,24,156),(3,25,525),(4,5,429),(4,6,533),(4,7,110),(4,8,483),
        (4,9,448),(4,10,190),(4,11,330),(4,12,68),(4,13,358),(4,14,377),(4,15,55),(4,16,499),
        (4,17,58),(4,18,189),(4,19,453),(4,20,471),(4,21,440),(4,22,510),(4,23,502),(4,24,527),
        (4,25,135),(5,6,250),(5,7,436),(5,8,105),(5,9,205),(5,10,243),(5,11,329),(5,12,389),
        (5,13,291),(5,14,165),(5,15,455),(5,16,126),(5,17,396),(5,18,375),(5,19,271),(5,20,309),
        (5,21,380),(5,22,167),(5,23,107),(5,24,251),(5,25,442),(6,7,586),(6,8,150),(6,9,84),
        (6,10,397),(6,11,256),(6,12,522),(6,13,530),(6,14,160),(6,15,577),(6,16,359),(6,17,526),
        (6,18,560),(6,19,105),(6,20,560),(6,21,626),(6,22,90),(6,23,333),(6,24,7),(6,25,600),
        (7,8,509),(7,9,502),(7,10,197),(7,11,416),(7,12,68),(7,13,289),(7,14,425),(7,15,67),
        (7,16,479),(7,17,69),(7,18,101),(7,19,520),(7,20,403),(7,21,354),(7,22,548),(7,23,488),
        (7,24,582),(7,25,24),(8,9,129),(8,10,312),(8,11,300),(8,12,454),(8,13,396),(8,14,133),
        (8,15,518),(8,16,209),(8,17,460),(8,18,462),(8,19,198),(8,20,413),(8,21,486),(8,22,62),
        (8,23,182),(8,24,153),(8,25,519),(9,10,315),(9,11,190),(9,12,438),(9,13,464),(9,14,77),
        (9,15,493),(9,16,327),(9,17,441),(9,18,479),(9,19,69),(9,20,506),(9,21,564),(9,22,96),
        (9,23,303),(9,24,79),(9,25,517)
    ]



    numero_vertices, numero_vertices_centrais, numero_arestas, graus_maximos, arestas, arestasEntreCentrais = ler_lista_arestas(lista_arestas, graus_maximos)

    solver, x = contruir_formulacao(numero_vertices, numero_vertices_centrais, numero_arestas, graus_maximos, arestas, arestasEntreCentrais)
    status = solver.Solve()
    print("Status:", status)
    if status == pywraplp.Solver.OPTIMAL:
        peso_total = sum(w for (u, v, w) in arestas if x[u, v].solution_value() > 0.5)
        print("Peso total da solução:", peso_total)
        desenhar_grafo(x, arestas)
