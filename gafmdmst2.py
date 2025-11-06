import random
import math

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

def crossover_one_point_v2(p1, p2, d, k, n_terminals):    
    child1 = [p1[i] if i % 2 == 0 else p2[i] for i in range(len(p1))]
    child2 = [p1[i] if i % 2 == 1 else p2[i] for i in range(len(p1))]
    return (repair_individual(child1, d, k, n_terminals),
            repair_individual(child2, d, k, n_terminals))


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
    deg_central = [d] * k
    
    current_sum = sum(deg_central) + n_terminals
    #remaining é o quanto que falta pra atingir o grau máximo da árvore
    remaining = target_sum - current_sum
    
    
    
    if remaining < 0:
        raise ValueError("Grau mínimo muito alto, impossível gerar indivíduo")
    
    while remaining > 0:
        idx = random.randint(0, k-1)
        #max extra serve pra dar um limite de graus que um central pode ter
        if max_extra is None or deg_central[idx] < d + max_extra:
            deg_central[idx] += 1
            remaining -= 1
    
    return deg_central

#calculo o peso total da arvore dando penalidades centrais-terminais
def fitness_function(edge, min_deg, degs):
    total = 0
    for u,v,cost in edge:
        total += cost
        if degs[u] < min_deg:
            total += 10000 * (min_deg - degs[u])
    return total

# def fitness_function(edge, min_deg, degs):
#     total = sum(c for u,v,c in edge)
#     for i,d in enumerate(degs):
#         if d < min_deg:
#             total += 1000 * (min_deg - d)
#         elif d > min_deg+2:  # penaliza excesso
#             total += 500 * (d - (min_deg+2))
#     return total



#viablizo a população randomica, retornando seus individuos junto com suas respectivas árvores
def viabilize_population(random_population, n_terminals, edges):
    return [build_tree_preserve_terminals(chromosome, n_terminals, edges) for chromosome in random_population ]
            

#inicio uma população randomica e jogo no kruskal modificado pra ele consertar as árvores
def initialize_population(size, n_central, min_deg, n_terminals, edges):
    random_population = [create_individual(n_central, min_deg, n_terminals) for i in range(0, size)]
    #print("populaco random:", random_population)
    viabilized_population = viabilize_population(random_population, n_terminals, edges)
    return viabilized_population

#função de reparo para crossovers e mutações para que as árvores geradas sigam as restrições correatamente
def repair_individual(individual, d, k, n_terminals, max_extra=None):
    """
    Repara um indivíduo para que a soma dos graus seja correta.
    - individual: lista de graus das centrais
    - d: grau mínimo por central
    - k: número de centrais
    - n_terminals: número de terminais (grau = 1 cada)
    - max_extra: limite máximo além de d (ou None para sem limite)
    """

    n_total = k + n_terminals
    target_sum = 2 * (n_total - 1)
    individual = individual[:]

    current_sum = sum(individual) + n_terminals

    while current_sum != target_sum:
        if current_sum < target_sum:
            idx = random.randrange(k)
            if max_extra is None or individual[idx] < d + max_extra:
                individual[idx] += 1
                current_sum += 1
        else:
            idx = random.randrange(k)
            if individual[idx] > d:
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



def mutation_flip(individual, d, k, n_terminals):
    ind = individual[:]
    i = random.randrange(len(ind))
    if ind[i] > d:
        ind[i] -= 1
    else:
        ind[i] += 1
    return repair_individual(ind, d, k, n_terminals)

def mutation_adaptative(individual, d, max_extra=None):
    ind = individual[:]
    k = len(ind)
    # pega índices que podem aumentar ou diminuir
    can_increase = [i for i in range(k) if max_extra is None or ind[i] < d + max_extra]
    can_decrease = [i for i in range(k) if ind[i] > d]

    if not can_increase and not can_decrease:
        return ind

    # escolhe aumentar ou diminuir
    if random.random() < 0.5 and can_increase:
        i = random.choice(can_increase)
        ind[i] += random.choice([1, 2])
    elif can_decrease:
        i = random.choice(can_decrease)
        ind[i] -= random.choice([1, 2])

    return repair_individual(ind, d, k, n_terminals)


def mutation_shake(individual, d, n_terminals, intensity=3):
    ind = individual[:]
    k = len(ind)
    for _ in range(intensity):
        idx = random.randrange(k)
        change = random.randint(1, 2)
        if random.random() < 0.5:
            ind[idx] += change
        else:
            ind[idx] = max(d, ind[idx] - change)
    return repair_individual(ind, d, k, n_terminals)



def elitism_f(population, fitness, n):
    sorted_pop = [p for _, p in sorted(zip(fitness, population), key=lambda x: x[0])]
    return sorted_pop[:n]


def partial_restart(population, n_central, min_deg, n_terminals, edges, fraction=0.2):
    n_replace = int(len(population) * fraction)
    for i in random.sample(range(len(population)), n_replace):
        # gera novo indivíduo aleatório
        new_ind = create_individual(n_central, min_deg, n_terminals)
        # viabiliza com build_tree
        population[i] = build_tree_preserve_terminals_v2(new_ind, n_terminals, edges)
    return population



#o algoritmo genético propriamente dito
def genetic_algorithm(n_centrais, n_terminais, min_deg, size_pop, edges,
                      generations=250, mutation_tax=0.99, elitismo_n=1):


    #ordeno as arestas com menor peso
    #CUIDADO!! PARA NÃO MODIFICAR ESSA LISTA EM OUTRAS FUNÇÕES, MANTENDO A LISTA SEMPRE ORDENADA!!!!!!!!!!!!!!!!!!
    edges = sorted(edges, key=lambda x: x[0])

    # cria uma população inicial
    #population = initialize_population(size_pop, n_centrais, min_deg, n_terminais, edges)
    population = create_initialize_population(size_pop, n_centrais, min_deg, n_terminais, edges)
    #population = initialize_population(int(size_pop/2), n_centrais, min_deg, n_terminais, edges) + create_initialize_population(int(size_pop/2), n_centrais, min_deg, n_terminais, edges)

    best_solution = min([fitness_function(tree, min_deg, degs) for degs, tree in population])
    generation_without_b = 0
    for generation in range(generations):

        

        # avalia o fitness de cada individuo
        fitness = [fitness_function(tree, min_deg, degs) for degs, tree in population]

        # new_population = elitism_f(population, fitness, int(0.1*size_pop))
        new_population = elitism_f(population, fitness, elitismo_n)

        while len(new_population) < size_pop:
            p1 = tournament_selection(population, fitness)[0]  # só pega graus
            p2 = tournament_selection(population, fitness)[0]
            c1, c2 = crossover_one_point_v2(p1, p2, min_deg, n_centrais, n_terminais)
            # c2 = crossover_structured(p1, p2, min_deg, n_centrais, n_terminais)

            #mutação randomica data uma taxa em um dos individuos
            if random.random() < mutation_tax:
                # c1 = mutation_flip(c1, min_deg, n_centrais, n_terminais)
                c1 = mutation_adaptative(c1, min_deg)
            if random.random() < mutation_tax:
                c2 = mutation_adaptative(c2, min_deg)
                # c2 = mutation_flip(c2, min_deg, n_centrais, n_terminais)

            # viabiliza antes de adicionar
            try:
                new_population.append(build_tree_preserve_terminals_v2(c1, n_terminais, edges))
                if len(new_population) < size_pop:
                    new_population.append(build_tree_preserve_terminals_v2(c2, n_terminais, edges))
            except:
                pass  # às vezes não consegue viabilizar

        population = new_population[:size_pop]

        best_fit = min([fitness_function(tree, min_deg, degs) for degs, tree in population])
        print(f"Geração {generation}: melhor fitness = {best_fit}")
        if best_fit < best_solution:
            best_solution = best_fit
            generation_without_b = 0
        else:
            generation_without_b += 1


        #Se em 50 gerações não ocorrer melhora, aplica restart parcial
        if generation_without_b == 50:
            population = partial_restart(population, fraction=0.5, 
                                 n_central=n_centrais, 
                                 min_deg=min_deg, 
                                 n_terminals=n_terminais, 
                                 edges=edges)
            generation_without_b = 0

        #Se em 50 gerações não ocrrer melhora, reseta a população e gera outra do zero
        # if generation_without_b == 50:
        #     population = create_initialize_population(size_pop, n_centrais, min_deg, n_terminais, edges)
        #     generation_without_b = 0

    return population, best_fit


d = 3
k = 10
n_terminals = 16
# deg_central = create_individual(k, d,  n_terminals)  

# print("deg centrais:", deg_central)

# edges = []
# n_total = k + n_terminals
# for i in range(n_total):
#     for j in range(i+1, n_total):
#         edges.append((random.randint(1,10), i, j))

# edges = [(6, 0, 4), (5, 0, 5), (9, 0, 6), (2, 0, 7), (4, 0, 8), (8, 0, 9), (2, 0, 10), (2, 0, 11), (7, 0, 12), (6, 1, 4), (8, 1, 5), (6, 1, 6), (10, 1, 7), (9, 1, 8), (3, 1, 9), (1, 1, 10), (2, 1, 11), (8, 1, 12), (8, 2, 4), (5, 2, 5), (5, 2, 6), (9, 2, 7), (6, 2, 8), (10, 2, 9), (5, 2, 10), (9, 2, 11), (5, 2, 12), (2, 3, 4), (5, 3, 5), (4, 3, 6), (4, 3, 7), (1, 3, 8), (6, 3, 9), (7, 3, 10), (5, 3, 11), (6, 3, 12), (4, 0, 1), (6, 0, 2), (7, 0, 3), (1, 1, 2), (3, 1, 3), (4, 2, 3)]


#essa e uma instancia válida passada pelo professor em uma de suas cadeiras
edges = [
    (231,0,1),(172,0,2),(329,0,3),(201,0,4),(246,0,5),(418,0,6),(190,0,7),(324,0,8),
    (338,0,9),(33,0,10),(315,0,11),(148,0,12),(192,0,13),(260,0,14),(215,0,15),(299,0,16),
    (157,0,17),(142,0,18),(372,0,19),(293,0,20),(294,0,21),(368,0,22),(304,0,23),(415,0,24),
    (196,0,25),(80,1,2),(297,1,3),(256,1,4),(289,1,5),(289,1,6),(334,1,7),(289,1,8),(209,1,9),
    (198,1,10),(85,1,11),(266,1,12),(415,1,13),(156,1,14),(307,1,15),(406,1,16),(266,1,17),
    (348,1,18),(199,1,19),(499,1,20),(520,1,21),(292,1,22),(394,1,23),(283,1,24),(354,1,25),
    (242,2,3),(260,2,4),(216,2,5),(274,2,6),(314,2,7),(234,2,8),(189,2,9),(141,2,10),(150,2,11),
    (249,2,12),(344,2,13),(117,2,14),(303,2,15),(327,2,16),(252,2,17),(305,2,18),(207,2,19),
    (422,2,20),(449,2,21),(252,2,22),(317,2,23),(269,2,24),(330,2,25),(490,3,4),(107,3,5),
    (153,3,6),(516,3,7),(8,3,8),(136,3,9),(318,3,10),(308,3,11),(461,3,12),(398,3,13),
    (141,3,14),(524,3,15),(206,3,16),(467,3,17),(467,3,18),(204,3,19),(413,3,20),(487,3,21),
    (64,3,22),(179,3,23),(156,3,24),(525,3,25),(429,4,5),(533,4,6),(110,4,7),(483,4,8),
    (448,4,9),(190,4,10),(330,4,11),(68,4,12),(358,4,13),(377,4,14),(55,4,15),(499,4,16),
    (58,4,17),(189,4,18),(453,4,19),(471,4,20),(440,4,21),(510,4,22),(502,4,23),(527,4,24),
    (135,4,25),(250,5,6),(436,5,7),(105,5,8),(205,5,9),(243,5,10),(329,5,11),(389,5,12),
    (291,5,13),(165,5,14),(455,5,15),(126,5,16),(396,5,17),(375,5,18),(271,5,19),(309,5,20),
    (380,5,21),(167,5,22),(107,5,23),(251,5,24),(442,5,25),(586,6,7),(150,6,8),(84,6,9),
    (397,6,10),(256,6,11),(522,6,12),(530,6,13),(160,6,14),(577,6,15),(359,6,16),(526,6,17),
    (560,6,18),(105,6,19),(560,6,20),(626,6,21),(90,6,22),(333,6,23),(7,6,24),(600,6,25),
    (509,7,8),(502,7,9),(197,7,10),(416,7,11),(68,7,12),(289,7,13),(425,7,14),(67,7,15),
    (479,7,16),(69,7,17),(101,7,18),(520,7,19),(403,7,20),(354,7,21),(548,7,22),(488,7,23),
    (582,7,24),(24,7,25),(129,8,9),(312,8,10),(300,8,11),(454,8,12),(396,8,13),(133,8,14),
    (518,8,15),(209,8,16),(460,8,17),(462,8,18),(198,8,19),(413,8,20),(486,8,21),(62,8,22),
    (182,8,23),(153,8,24),(519,8,25),(315,9,10),(190,9,11),(438,9,12),(464,9,13),(77,9,14),
    (493,9,15),(327,9,16),(441,9,17),(479,9,18),(69,9,19),(506,9,20),(564,9,21),(96,9,22),
    (303,9,23),(79,9,24),(517,9,25)
]

population, best_fit = genetic_algorithm(k, n_terminals, d, 2000, edges)

# print(population)



#pop = create_initialize_population(4, k, d, n_terminals, edges)
#print(pop)

# tree, deg_final = build_tree_preserve_terminals(deg_central, n_terminals, edges)

# deg_central2 = deg_final[:3] 

# tree2, deg_final2 = build_tree_preserve_terminals(deg_central2, n_terminals, edges)

# print("Arestas da árvore (u,v,custo):")
# for e in tree:
#     print(e)

# print("\nGraus finais dos nós:", deg_final)
# print("Soma total de graus:", sum(deg_final))

# print("\n\nArestas da árvore (u,v,custo):")
# print(deg_central2)
# for e in tree2:
#     print(e)

# print("\nGraus finais dos nós:", deg_final2)
# print("Soma total de graus:", sum(deg_final2))
# print("Fitness:", fitness_function(tree2, d, deg_final2))
