import random
import math
import networkx as nx
from collections import deque
import matplotlib.pyplot as plt
import heapq

def draw_tree(tree_edges, n_central, n_terminals):
    import networkx as nx
    import matplotlib.pyplot as plt

    G = nx.Graph()
    n_total = n_central + n_terminals

    # adiciona nós
    for i in range(n_total):
        G.add_node(i)

    # adiciona arestas com pesos
    for u, v, cost in tree_edges:
        G.add_edge(u, v, weight=cost)

    # cores dos nós
    node_colors = ['skyblue' if i < n_central else 'lightcoral' for i in range(n_total)]

    # positions hierárquico: centrais em cima, terminais embaixo
    pos = {}
    # centrais
    angle_step = 360 / n_central
    radius_central = 3
    for i in range(n_central):
        angle = math.radians(i * angle_step)
        pos[i] = (radius_central * math.cos(angle), radius_central * math.sin(angle))
    # terminais
    radius_terminal = 6
    for t in range(n_central, n_total):
        # conecta visualmente o terminal ao seu central mais próximo na árvore
        connected_central = [u for u,v,c in tree_edges if (v==t and u<n_central) or (u==t and v<n_central)][0]
        cx, cy = pos[connected_central]
        pos[t] = (cx + random.uniform(-1,1), cy - 2)  # ligeiramente espalhado embaixo

    plt.figure(figsize=(15,10))
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=900, font_size=10)

    # desenha pesos das arestas
    edge_labels = {(u, v): cost for u, v, cost in tree_edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='green', font_size=9)

    plt.title("Árvore gerada", fontsize=16)
    plt.axis('off')
    plt.show()



# aqui eu defino um conjunto para criação da árvore sem geração de ciclos
class UnionFind:

    #recebe a quantidade de vértices e cria um conjunto para todos os rotulos
    #no começo cada rotulo e uma subarvore de apenas um vertice, logo, seu rank começa 0
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0]*n

    #aqui eu pego o representante de uma subárvore
    def find(self, u):
        if self.parent[u] != u:
            self.parent[u] = self.find(self.parent[u])
        return self.parent[u]

    #une duas subárvores
    def union(self, u, v):
        ru, rv = self.find(u), self.find(v)
        #se ambas tiverem o mesmo representante, então estão na mesma árvore
        if ru == rv:
            return False
        # se a arvore ru for menor que rv, então o representante de ru agora é rv
        if self.rank[ru] < self.rank[rv]:
            self.parent[ru] = rv
        #contrário da anterior
        elif self.rank[ru] > self.rank[rv]:
            self.parent[rv] = ru
        #se as duas tiverem o mesmo taamanho, plugo arbitrariamente uma na outra e subo o rank
        else:
            self.parent[rv] = ru
            self.rank[ru] += 1
        return True


def _perm_weighted(edges, pref_fn, rng: random.Random):
    """
    Gera uma permutação ponderada das arestas usando Efraimidis–Spirakis:
      chave k_i = -ln(U_i) / pref_i, e ordena por k_i crescente.
    Quanto maior 'pref_i', mais cedo a aresta tende a aparecer.
    """
    keys = []
    for e in edges:
        w = e[2]
        pref = pref_fn(w)
        if not math.isfinite(pref) or pref <= 0:
            raise ValueError(f"pref_fn(w) deve ser > 0 e finito; obtido {pref} para w={w}")
        u = rng.random()
        # Evitar log(0)
        while u <= 0.0:
            u = rng.random()
        k = -math.log(u) / pref
        keys.append((k, e))
    keys.sort(key=lambda t: t[0])  # menor k vem primeiro
    return [e for _, e in keys]

def shuffle(edges, rng, beta, pref_fn, mode, eps_inv: float = 1e-9):
    if mode == "uniform":
        E = edges[:]
        rng.shuffle(E) 
        return E
    else:
        # define pref_fn padrão se nada foi fornecido
        if pref_fn is None:
            if beta is not None:
                pref_fn = lambda w: math.exp(-beta * w)  # favorece arestas leves de forma 'temperada'
            else:
                pref_fn = lambda w: 1.0 / (w + eps_inv)   # aproxima 'menor peso = maior preferência'
        
        return _perm_weighted(edges, pref_fn, rng)
    
def create_initialize_population(size, n_central, min_deg, n_terminals, edges, seed = None):
    #total de vértices
    n_total = n_central + n_terminals

    #Arestas entre os centrais
    GC = [(cost, u, v) for cost, u, v in edges if u < n_central and v < n_central]
    #Arestas entre Terminais e Centrais
    TC = [(cost, u, v) for cost, u, v in edges if not (u < n_central and v < n_central)]
    TC.sort(key=lambda x: x[0])

    rng = random.Random(seed) if seed is not None else random 

    population = []
    for p in range(size):
        #Quantidade máxima de arestas entre os centrais
        K = n_central*min_deg
        #Quantidade total de arestas
        M = 2*(n_central - 1) + n_terminals 

        #crio um conjunto pra geração da floresta
        uf = UnionFind(n_central)    
              
        #aqui onde guardo a árvore gerada
        tree = []    
        deg_actual = [0]*n_total

        #Gerando arvore entre centrais de forma aleatoria e garantindo que podemos gerar uma solução viável depois usando os terminais
        #rng.shuffle(GC) 
        if p % 2 == 0:
            GC = shuffle(GC, rng, 2.0, None, 'uniform')
        else:
            GC = shuffle(GC, rng, 2.0, None, 'weighted')
        for cost, u, v in GC:#Percorrendo em ordem aleatoria
            if uf.find(u) != uf.find(v):
                k_ = (deg_actual[u] < min_deg)*1 + (deg_actual[v] < min_deg)*1
                if M - 2 >= K - k_:
                    M = M - 2
                    K = K - k_

                    tree.append((u,v,cost))
                    deg_actual[u] += 1
                    deg_actual[v] += 1
                    uf.union(u,v)

                    if len(tree) == n_central - 1:
                        break
        
        #Conectando os terminais 
        #rng.shuffle(TC) 
        for cost, u, v in TC:#Percorrendo em ordem aleatoria
            central = u if u < n_central else v
            terminal = u if v == central else v

            if deg_actual[terminal] == 0:
                k_ = (deg_actual[central] < min_deg)*1
                if M - 1 >= K - k_:
                    M = M - 1
                    K = K - k_

                    tree.append((u,v,cost))
                    deg_actual[u] += 1
                    deg_actual[v] += 1

                    if len(tree) == n_total - 1:
                        break        
        population.append((deg_actual[:n_central], tree))
    return population



def build_tree_preserve_terminals_v2(deg_central, n_terminals, edges):

    #deg central é o individuo em si, aqui eu tento construir com basicamente a mesma estrutura
    #do individuo, mas na maioria das vezes não e possivel, então ele pode criar outro

    n_central = len(deg_central)
    #total de vértices
    n_total = n_central + n_terminals

    #lista com os graus já determinados (grau 1 pros terminais)
    degree_min = deg_central + [1]*n_terminals
    # no começo, a floresta e composta por vértices isolados, então o grau de todos é 0
    deg_actual = [0]*n_total
    #aqui onde guardo a árvore gerada
    tree = []

    #crio um conjunto pra geração da floresta
    uf = UnionFind(n_total)
    #Quantidade de graus para os centrais
    K = sum(deg_central)
    #Quantidade total graus
    M = 2*(n_central - 1) + n_terminals 
    #Arestas entre os centrais
    GC = [(cost, u, v) for cost, u, v in edges if u < n_central and v < n_central]
    GC.sort(key=lambda x: x[0])
    #Arestas entre Terminais e Centrais
    TC = [(cost, u, v) for cost, u, v in edges if not (u < n_central and v < n_central)]
    TC.sort(key=lambda x: x[0])

    for cost, u, v in GC:
        if uf.find(u) != uf.find(v):
            #if (deg_actual[u] < degree_min[u]) and (deg_actual[v] < degree_min[v]):
                k_ = (deg_actual[u] < degree_min[u])*1 + (deg_actual[v] < degree_min[v])*1
                if M - 2 >= K - k_:
                    M = M - 2
                    K = K - k_

                    tree.append((u,v,cost))
                    deg_actual[u] += 1
                    deg_actual[v] += 1
                    uf.union(u,v)

                    if len(tree) == n_central - 1:
                        break
    
    #Conectando os terminais 
    for cost, u, v in TC:#Percorrendo em ordem aleatoria
        central = u if u < n_central else v
        terminal = u if v == central else v

        if deg_actual[terminal] == 0:
            #if (deg_actual[central] < degree_min[central]):
                k_ = (deg_actual[central] < degree_min[central])*1
                if M - 1 >= K - k_:
                    M = M - 1
                    K = K - k_

                    tree.append((u,v,cost))
                    deg_actual[u] += 1
                    deg_actual[v] += 1

                    if len(tree) == n_total - 1:
                        break 

    return deg_actual[:n_central], tree

def crossover_one_point_v2(p1, p2, min_deg_vec, k, n_terminals):
    point = random.randint(1, len(p1)-1)
    child1 = p1[:point] + p2[point:]
    child2 = p2[:point] + p1[point:]
    return (repair_individual(child1, min_deg_vec, k, n_terminals),
            repair_individual(child2, min_deg_vec, k, n_terminals))


#kruskal modificado para gerar uma arvore com base em um individuo válido
#caso não consiga criar, ele tenta arrumar o individuo para sempre ter algo pra retornar e evitar erros
#então, esse cara tenta seguir a risca os graus de deg_central, mas se nao conseguir ele modifica, então meio que o problema cai em graus exatos
def build_tree_preserve_terminals(deg_central, n_terminals, edges):

    #deg central é o individuo em si, aqui eu tento construir com basicamente a mesma estrutura
    #do individuo, mas na maioria das vezes não e possivel, então ele pode criar outro

    n_central = len(deg_central)
    #total de vértices
    n_total = n_central + n_terminals

    #lista com os graus já determinados (grau 1 pros terminais)
    degree_min = deg_central + [1]*n_terminals
    # no começo, a floresta e composta por vértices isolados, então o grau de todos é 0
    deg_actual = [0]*n_total
    #aqui onde guardo a árvore gerada
    tree = []

    #crio um conjunto pra geração da floresta
    uf = UnionFind(n_total)

    #ordeno as arestas com menor peso
    #edges = sorted(edges, key=lambda x: x[0])

    #crio duas listas que representam os terminais e os centrais
    terminals = list(range(n_central, n_total))
    centrals = list(range(n_central))

   #para cara terminal t, eu alocá-lo a um central
    for t in terminals:
        
        # tento construi a arvore com a configuração exata do individuo passado, logo aqui todos os centrais
        # que ainda tem graus faltando, pra tentar seguir bem a estrutura do individuo
        possible = [c for c in centrals if deg_actual[c] < degree_min[c]]

        #se não existirem mais centrais, mas ainda existem terminais, então a estrutura do individuo
        # não pode ser seguida, logo eu aumento a capacidade dos centrais pro máximo possível
        if not possible:
            possible = [c for c in centrals if deg_actual[c] < n_total-1]

        #pego as arestas onde tem centrais que podem ser usados
        candidates = [(c,u,v) for c,u,v in edges if (u==t and v in possible) or (v==t and u in possible)]
        
        # se não tiver nenhum candidato, retorna um erro indicando que impossivel
        if not candidates:
            raise ValueError(f"Terminal {t} não conseguiu se conectar a nenhuma central")

        #essa parte e importante pra gerar diversidade
        #aqui eu não simplesmente pego o minimo das arestas, mas crio um sorteio entre as 3 melhores arestas
        #pra gerar diversidade
        candidates.sort(key=lambda x: x[0])
        top_k = candidates[:3]  
        cost, u, v = random.choice(top_k)
        tree.append((u,v,cost))

        #aumento o grau de ambos os vértices e faço a união das duas subárvores
        deg_actual[u] += 1
        deg_actual[v] += 1
        uf.union(u,v)

    #agora eu plugo os centrais em outros centrais para garantir uma árvore válida
    while len(tree) < n_total - 1:
        candidates = []

        #tento plugar os centrais seguindo a estrutura do individuo
        for cost, u, v in edges:

            if uf.find(u) != uf.find(v):
                #caso um dos vértices seja terminal, então já está conectado
                if u in terminals or v in terminals:
                    continue
                
                #se um dos centrais tiver grau menor que o do individuo, então e um candidato pra ser plugado
                if deg_actual[u] < degree_min[u] or deg_actual[v] < degree_min[v]:
                    candidates.append((cost,u,v))

        #se não deu pra seguir a estrutura, quer dizer que todos os centrais já estão cheios, logo
        #os candidatos podem ser todos as arestas que ainda não estão conectadas
        if not candidates:
            for cost, u, v in edges:
                if uf.find(u) != uf.find(v) and u not in terminals and v not in terminals:
                    candidates.append((cost,u,v))

        #essa parte e importante pra gerar diversidade
        candidates.sort(key=lambda x: x[0])
        top_k = candidates[:3]  
        cost, u, v = random.choice(top_k)

        tree.append((u,v,cost))
        deg_actual[u] += 1
        deg_actual[v] += 1
        uf.union(u,v)

    return deg_actual[:n_central], tree


#função um individuo viável, mas que pode não ser estruturalmente correto
def create_individual(k, d, n_terminals, max_extra=None):
    n_total = k + n_terminals

    # esse e o total de graus possivel na arvore
    target_sum = 2 * (n_total - 1)
    
    #inicia todo central com o grau minimo
    deg_central = list(min_deg_vec)
    
    current_sum = sum(deg_central) + n_terminals
    #remaining é o quanto que falta pra atingir o grau máximo da árvore
    remaining = target_sum - current_sum
    
    
    
    if remaining < 0:
        raise ValueError("Grau mínimo muito alto, impossível gerar indivíduo")
    
    while remaining > 0:
        idx = random.randint(0, k-1)
        #max extra serve pra dar um limite de graus que um central pode ter
        if max_extra is None or deg_central[idx] < min_deg_vec[idx] + (max_extra if max_extra is not None else remaining):
            deg_central[idx] += 1
            remaining -= 1
    
    return deg_central

#calculo o peso total da arvore dando penalidades centrais-terminais
def fitness_function(edges, min_deg_vec, degs):
    total = sum(cost for _, _, cost in edges)
    penalty = 0
    for i in range(len(degs)):
        if degs[i] < min_deg_vec[i]:
            penalty += 100 * (min_deg_vec[i] - degs[i])
    return total + penalty

#viablizo a população randomica, retornando seus individuos junto com suas respectivas árvores
def viabilize_population(random_population, n_terminals, edges):
    return [build_tree_preserve_terminals(chromosome, n_terminals, edges) for chromosome in random_population ]
            

#inicio uma população randomica e jogo no kruskal modificado pra ele consertar as árvores
def initialize_population(size, n_central, min_deg_vec, n_terminals, edges):
    random_population = [create_individual(n_central, min_deg_vec, n_terminals) for i in range(0, size)]
    #print("populaco random:", random_population)
    viabilized_population = viabilize_population(random_population, n_terminals, edges)
    return viabilized_population

# função de reparo para crossovers e mutações para que as árvores geradas sigam as restrições correatamente
import random



def repair_individual(individual, min_deg_central, k, n_terminals, max_extra=None):
    """
    Repara um indivíduo para que a soma dos graus seja correta.
    """
    n_total = k + n_terminals
    target_sum = 2 * (n_total - 1)
    individual = individual[:]

    # garante mínimos
    for i in range(k):
        if individual[i] < min_deg_central[i]:
            individual[i] = min_deg_central[i]

    current_sum = sum(individual) + n_terminals

    while current_sum != target_sum:
        if current_sum < target_sum:
            valid_indices = [i for i in range(k) if max_extra is None or individual[i] < min_deg_central[i] + max_extra]
            if not valid_indices:
                break  # não há como aumentar mais
            idx = random.choice(valid_indices)
            individual[idx] += 1
            current_sum += 1
        else:  # current_sum > target_sum
            
            valid_indices = [i for i in range(k) if individual[i] > min_deg_central[i]]
            if not valid_indices:
                break  # não há como diminuir mais
            idx = random.choice(valid_indices)
            individual[idx] -= 1
            current_sum -= 1

    return individual


def tournament_selection(population, fitness):
    i, j = random.sample(range(len(population)), 2)
    return population[i] if fitness[i] < fitness[j] else population[j]

def crossover_one_point(p1, p2, d, k, n_terminals):
    point = random.randint(1, len(p1)-1)
    child1 = p1[:point] + p2[point:]
    child2 = p2[:point] + p1[point:]
    return (repair_individual(child1, d, k, n_terminals),
            repair_individual(child2, d, k, n_terminals))



def mutation_adaptative(individual, min_deg_vec, max_extra=None):
    ind = individual[:]
    k = len(ind)
    can_increase = [i for i in range(k) if max_extra is None or ind[i] < min_deg_vec[i] + max_extra]
    can_decrease = [i for i in range(k) if ind[i] > min_deg_vec[i]]

    if not can_increase and not can_decrease:
        return ind

    if random.random() < 0.5 and can_increase:
        i = random.choice(can_increase)
        ind[i] += random.choice([1, 2])
    elif can_decrease:
        i = random.choice(can_decrease)
        ind[i] -= random.choice([1, 2])

    return repair_individual(ind, min_deg_vec, k, n_terminals=len(ind) - k if len(ind) > k else 0)


def elitism_f(population, fitness, n):
    sorted_pop = [p for _, p in sorted(zip(fitness, population), key=lambda x: x[0])]
    return sorted_pop[:n]



def build_tree_pspt_stochastic(deg_central, n_terminals, edges, beta=0.9, lambd=0.5, temperature=0.9):
    """
    PSPT rápido, estocástico e consistente.
    - Terminais permanecem folhas.
    - Graus são exatamente os da árvore final.
    - Estocasticidade via Prim + alocação suave de terminais.
    """
    n_central = len(deg_central)
    n_total = n_central + n_terminals

    # --- adjacência ---
    adj = [[] for _ in range(n_total)]
    for cost, u, v in edges:
        adj[u].append((cost, v))
        adj[v].append((cost, u))

    # --- fase 1: Prim estocástico só entre centrais ---
    in_tree = [False] * n_total
    tree = []
    start = random.randrange(n_central)
    in_tree[start] = True

    heap = []
    for cost, v in adj[start]:
        if v < n_central:
            adj_cost = cost * (1 + beta * random.random()) - lambd * deg_central[start]
            heapq.heappush(heap, (adj_cost, cost, start, v))

    while heap and sum(in_tree[:n_central]) < n_central:
        adj_cost, real_cost, u, v = heapq.heappop(heap)
        if in_tree[v]:
            continue
        tree.append((u, v, real_cost))
        in_tree[v] = True
        for cost, w in adj[v]:
            if w < n_central and not in_tree[w]:
                adj_cost = cost * (1 + beta * random.random()) - lambd * deg_central[v]
                heapq.heappush(heap, (adj_cost, cost, v, w))

    # --- calcula graus atuais ---
    deg_actual = [0] * n_total
    for u, v, _ in tree:
        deg_actual[u] += 1
        deg_actual[v] += 1

    # --- fase 2: ligação estocástica dos terminais ---
    terminals = list(range(n_central, n_total))
    random.shuffle(terminals)  # ordem aleatória

    free_centrals = [i for i in range(n_central) if deg_actual[i] < deg_central[i]]

    for t in terminals:
        # centrais possíveis com espaço disponível e aresta existente
        candidates = []
        for c in free_centrals:
            for cost, v in adj[c]:
                if v == t:
                    candidates.append((c, cost))
        if not candidates:
            # fallback: qualquer central, com custo penalizado
            for c in range(n_central):
                for cost, v in adj[c]:
                    if v == t:
                        candidates.append((c, cost * 1.5))
        if not candidates:
            continue  # sem conexão possível (degrau raro)

        # --- softmin (quanto menor custo, maior probabilidade) ---
        weights = [math.exp(-cost / max(temperature, 1e-6)) for _, cost in candidates]
        total = sum(weights)
        probs = [w / total for w in weights]
        chosen = random.choices(candidates, weights=probs, k=1)[0]

        c, chosen_cost = chosen
        tree.append((c, t, chosen_cost))
        deg_actual[c] += 1
        deg_actual[t] = 1
        if deg_actual[c] >= deg_central[c]:
            free_centrals.remove(c)

    # --- recalcula graus finais para consistência ---
    deg_actual = [0] * n_total
    for u, v, _ in tree:
        deg_actual[u] += 1
        deg_actual[v] += 1

    return deg_actual[:n_central], tree


def find_cycle(tree_edges, new_edge):
    u0, v0 = new_edge[1], new_edge[2]
    adj = {}
    for w, u, v in tree_edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    queue = deque([u0])
    parent = {u0: None}

    while queue:
        node = queue.popleft()
        if node == v0:
            break
        for neighbor in adj.get(node, []):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)

    if v0 not in parent:
        return []

    path = []
    node = v0
    while node is not None:
        path.append(node)
        node = parent[node]
    path = path[::-1]

    edges_in_path = []
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        for e in tree_edges:
            if set(e[1:]) == {u, v}:
                edges_in_path.append(e)
                break
    # adiciona a nova aresta para formar o ciclo completo
    edges_in_path.append(new_edge)
    return edges_in_path


def local_search(individual, edges, min_deg_vec, n_terminals, max_iter=100, temp=0.1, cooling=0.98):
    deg_central, tree_edges = individual
    n_central = len(deg_central)
    n_total = max(max(u, v) for _, u, v in tree_edges) + 1

    best_tree = tree_edges[:]
    best_deg = deg_central[:]
    best_fit = fitness_function(best_tree, min_deg_vec, best_deg)

    for _ in range(max_iter):
        edges_set = {(min(u,v), max(u,v)) for _,u,v in best_tree}
        candidate_edges = [e for e in edges if (min(e[1], e[2]), max(e[1], e[2])) not in edges_set]
        if not candidate_edges:
            break

        new_edge = random.choice(candidate_edges)
        cycle = find_cycle(best_tree, new_edge)
        if not cycle:
            continue

        improved = False
        for remove_edge in random.sample(cycle, len(cycle)):
            if remove_edge == new_edge:
                continue

            new_tree = [e for e in best_tree if e != remove_edge] + [new_edge]

            deg_actual = [0]*n_total
            for _, u, v in new_tree:
                deg_actual[u] += 1
                deg_actual[v] += 1
            new_deg_central = deg_actual[:n_central]

            new_fit = fitness_function(new_tree, min_deg_vec, new_deg_central)

            if new_fit < best_fit or random.random() < math.exp((best_fit - new_fit) / temp):
                best_tree = new_tree
                best_deg = new_deg_central
                best_fit = new_fit
                improved = True
                break

        temp *= cooling

    return best_deg, best_tree





def mutation_super_aggressive(individual, min_deg_vec, max_extra=None):
    """
    Mutação agressiva para aumentar diversidade:
    - Modifica múltiplos centrais.
    - Faz swaps e ajustes aleatórios.
    - Garante restrições de grau.
    """
    ind = individual[:]
    k = len(ind)
    n_changes = max(1, k // 2)  # quantos genes serão modificados

    for _ in range(n_changes):
        i, j = random.sample(range(k), 2)
        
        # calcula quanto é possível transferir de i para j
        max_transfer = ind[i] - min_deg_vec[i]
        if max_extra is not None:
            max_transfer = min(max_transfer, min_deg_vec[j] + max_extra - ind[j])
        if max_transfer > 0:
            delta = random.randint(1, max_transfer)
            ind[i] -= delta
            ind[j] += delta

    # ainda podemos fazer um aumento aleatório em alguns centrais
    for i in range(k):
        if max_extra is None or ind[i] < min_deg_vec[i] + (max_extra or 5):
            if random.random() < 0.3:
                ind[i] += random.randint(1, 2)

    # repara para garantir soma de graus correta
    return repair_individual(ind, min_deg_vec, k, n_terminals=0, max_extra=max_extra)



#o algoritmo genético propriamente dito
def genetic_algorithm(n_centrais, n_terminais, min_deg_vec, size_pop, edges,
                      generations=150, mutation_tax=0.5, elitismo_n=15,
                      local_search_top=5, local_iter=100):

    # ordena as arestas pelo peso (não modifica original)
    edges = sorted(edges, key=lambda x: x[0])

    # cria população inicial
    population = initialize_population(size_pop, n_centrais, min_deg_vec, n_terminais, edges)

    best_solution = min([fitness_function(tree, min_deg_vec, degs) for degs, tree in population])
    generation_without_b = 0

    for generation in range(generations):
        # avalia o fitness
        fitness = [fitness_function(tree, min_deg_vec, degs) for degs, tree in population]

        # elitismo
        new_population = elitism_f(population, fitness, elitismo_n)

        # preenche população
        while len(new_population) < size_pop:
            p1 = tournament_selection(population, fitness)[0]
            p2 = tournament_selection(population, fitness)[0]
            c1, c2 = crossover_one_point_v2(p1, p2, min_deg_vec, n_centrais, n_terminais)

            if random.random() < mutation_tax:
                c1 = mutation_super_aggressive(c1, min_deg_vec, max_extra=5)
            if random.random() < mutation_tax:
                c2 = mutation_super_aggressive(c2, min_deg_vec, max_extra=5)


            try:
                if (generation <= 150):
                    new_population.append(build_tree_pspt_stochastic(c1, n_terminais, edges))
                    if len(new_population) < size_pop:
                        new_population.append(build_tree_pspt_stochastic(c2, n_terminais, edges))
                else:
                    new_population.append(build_tree_preserve_terminals_v2(c1, n_terminais, edges))
                    if len(new_population) < size_pop:
                        new_population.append(build_tree_preserve_terminals_v2(c2, n_terminais, edges))
            except:
                pass

        population = new_population[:size_pop]

        # --- aplica busca local nos top N ---
        # obtém índices dos melhores indivíduos
        fitness = [fitness_function(tree, min_deg_vec, degs) for degs, tree in population]
        top_indices = sorted(range(len(population)), key=lambda i: fitness[i])[:local_search_top]

        for idx in top_indices:
            population[idx] = local_search(population[idx], edges, min_deg_vec, n_terminais, max_iter=local_iter)

        # atualiza melhor solução
        fitness = [fitness_function(tree, min_deg_vec, degs) for degs, tree in population]
        best_idx = min(range(len(population)), key=lambda i: fitness[i])
        best_fit = fitness[best_idx]

        print(f"Geração {generation}: melhor fitness = {best_fit}")

        if best_fit < best_solution:
            best_solution = best_fit
            generation_without_b = 0
        else:
            generation_without_b += 1

    return population, best_fit



def ler_arquivo(caminho_arquivo):
    with open(caminho_arquivo, 'r') as f:
        linhas = [linha.strip() for linha in f if linha.strip()]

    # --- primeira linha: números principais ---
    numero_vertices, numero_vertices_centrais, numero_arestas = map(int, linhas[0].split())
    numero_terminais = numero_vertices - numero_vertices_centrais

    # --- próximas linhas: centrais e graus máximos ---
    min_deg_vec = []
    for i in range(1, 1 + numero_vertices_centrais):
        parts = linhas[i].split()
        # aceita linha com um inteiro -> grau; se tiver mais, assume primeiro é grau
        d = int(parts[1])
        min_deg_vec.append(d)

    # --- demais linhas: arestas e pesos ---
    arestas = []
    for linha in linhas[numero_vertices_centrais + 1:]:
        u, v, peso = map(int, linha.split())
        arestas.append((peso, u-1, v-1))  # peso primeiro!

    

    return numero_vertices_centrais, numero_terminais, arestas, min_deg_vec

k, n_terminals, edges, min_deg_vec = ler_arquivo("./instances/tb8ch10_0.txt")

population, best_fit = genetic_algorithm(k, n_terminals, min_deg_vec, 400, edges)
deg_central, tree_edges = min(population, key=lambda x: fitness_function(x[1], x[0] , x[0]))
print(deg_central)
print(min_deg_vec)
draw_tree(tree_edges, k, n_terminals)