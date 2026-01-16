import numpy as np
import random
import copy
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Helper class for Individual
class Individual:
    def __init__(self, x, c):
        self.x = x # Binary
        self.c = c # Integer
        self.objectives = [1e12, 1e12] # [Z1, Z2]
        self.rank = -1
        self.crowding_dist = 0.0
        
    def __repr__(self):
        return f"Ind(Rank={self.rank}, Obj={self.objectives})"

# Main NSGA-II Logic
class CustomNSGA2:
    def __init__(self, problem, pop_size=100, n_gen=50, crossover_prob=0.9, mutation_prob=0.1):
        self.problem = problem
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        
    def initialize_population(self):
        pop = []
        for _ in range(self.pop_size):
            # Random binary x
            x = np.random.randint(0, 2, self.problem.n_candidates)
            # Random integer c (1 to Max)
            max_piles = int(self.problem.xu[self.problem.n_candidates])
            c = np.random.randint(0, max_piles + 1, self.problem.n_candidates)
            
            # Simple fix: if x=0, c=0. if x=1, c >= MIN
            min_piles = config.MIN_PILES_PER_STATION
            for i in range(len(x)):
                if x[i] == 0:
                    c[i] = 0
                elif x[i] == 1:
                     if c[i] < min_piles:
                         c[i] = np.random.randint(min_piles, max_piles + 1)
                    
            ind = Individual(x, c)
            self.evaluate(ind)
            pop.append(ind)
        return pop
 
    def evaluate(self, ind):
        # Direct evaluation allowing in-place modification (Repair) of ind.c
        # Check if problem has 'model' attribute (EVChargingProblem)
        if hasattr(self.problem, 'model'):
            z1, z2 = self.problem.model.evaluate(ind.x, ind.c)
            ind.objectives = [z1, z2]
        else:
            # Fallback for generic problems
            full_vec = np.concatenate([ind.x, ind.c])
            out = {}
            self.problem._evaluate(full_vec, out)
            ind.objectives = out["F"]
 
    def fast_non_dominated_sort(self, population):
        fronts = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
            
            for q in population:
                # Check dominance
                # Assuming Minimization for both
                dominate_p_q = (p.objectives[0] <= q.objectives[0] and p.objectives[1] <= q.objectives[1]) and \
                               (p.objectives[0] < q.objectives[0] or p.objectives[1] < q.objectives[1])
                
                dominate_q_p = (q.objectives[0] <= p.objectives[0] and q.objectives[1] <= p.objectives[1]) and \
                               (q.objectives[0] < p.objectives[0] or q.objectives[1] < p.objectives[1])
                
                if dominate_p_q:
                    p.dominated_solutions.append(q)
                elif dominate_q_p:
                    p.domination_count += 1
            
            if p.domination_count == 0:
                p.rank = 0
                fronts[0].append(p)
        
        i = 0
        while len(fronts[i]) > 0:
            next_front = []
            for p in fronts[i]:
                for q in p.dominated_solutions:
                    q.domination_count -= 1
                    if q.domination_count == 0:
                        q.rank = i + 1
                        next_front.append(q)
            i += 1
            if len(next_front) > 0:
                fronts.append(next_front)
            else:
                break # No more fronts
                
        return fronts
 
    def calculate_crowding_distance(self, front):
        if len(front) == 0:
            return
            
        l = len(front)
        for p in front:
            p.crowding_dist = 0
            
        n_obj = len(front[0].objectives)
        
        for m in range(n_obj):
            # Sort by objective m
            front.sort(key=lambda x: x.objectives[m])
            
            front[0].crowding_dist = float('inf')
            front[-1].crowding_dist = float('inf')
            
            obj_min = front[0].objectives[m]
            obj_max = front[-1].objectives[m]
            
            if obj_max == obj_min:
                continue
                
            for i in range(1, l - 1):
                front[i].crowding_dist += (front[i+1].objectives[m] - front[i-1].objectives[m]) / (obj_max - obj_min)
 
    def tournament_selection(self, population):
        # Binary Tournament
        a, b = random.sample(population, 2)
        
        # Select better rank
        if a.rank < b.rank:
            return a
        elif b.rank < a.rank:
            return b
        else:
            # If same rank, select larger crowding distance
            if a.crowding_dist > b.crowding_dist:
                return a
            else:
                return b
 
    def crossover(self, p1, p2):
        # Uniform Crossover for Binary X
        c1_x = p1.x.copy()
        c2_x = p2.x.copy()
        
        mask = np.random.rand(len(c1_x)) < 0.5
        c1_x[mask], c2_x[mask] = c2_x[mask], c1_x[mask]
        
        # SBX-like or Intermediate Crossover for Integer C?
        # Let's use simple arithmetic mean logic or uniform swap for now 
        # since discrete values are small (0-20)
        c1_c = p1.c.copy()
        c2_c = p2.c.copy()
        
        mask_c = np.random.rand(len(c1_c)) < 0.5
        c1_c[mask_c], c2_c[mask_c] = c2_c[mask_c], c1_c[mask_c]
        
        return Individual(c1_x, c1_c), Individual(c2_x, c2_c)
 
    def mutation(self, ind):
        # Bit flip for X
        x_mut_mask = np.random.rand(len(ind.x)) < (1.0 / len(ind.x))
        ind.x[x_mut_mask] = 1 - ind.x[x_mut_mask]
        
        # Random step for C
        c_mut_mask = np.random.rand(len(ind.c)) < (1.0 / len(ind.c))
        max_piles = int(self.problem.xu[self.problem.n_candidates])
        # Also need min piles
        min_piles = config.MIN_PILES_PER_STATION
        
        # Add random noise (-2 to +2)
        noise = np.random.randint(-2, 3, size=len(ind.c))
        ind.c[c_mut_mask] += noise[c_mut_mask]
        ind.c = np.clip(ind.c, 0, max_piles)
        
        # Consistency Repair
        for i in range(len(ind.x)):
            if ind.x[i] == 0:
                ind.c[i] = 0
            elif ind.x[i] == 1:
                # Enforce min piles
                if ind.c[i] < min_piles:
                     ind.c[i] = min_piles

    def solve(self):
        print("Initializing Population...")
        population = self.initialize_population()
        self.fast_non_dominated_sort(population) # just for rank assignment
        
        for gen in range(self.n_gen):
            print(f"Generation {gen+1}/{self.n_gen}")
            
            # Create Offspring
            offspring = []
            while len(offspring) < self.pop_size:
                p1 = self.tournament_selection(population)
                p2 = self.tournament_selection(population)
                
                if random.random() < self.crossover_prob:
                    c1, c2 = self.crossover(p1, p2)
                else:
                    c1 = Individual(p1.x.copy(), p1.c.copy())
                    c2 = Individual(p2.x.copy(), p2.c.copy())
                    
                self.mutation(c1)
                self.mutation(c2)
                
                self.evaluate(c1)
                self.evaluate(c2)
                
                offspring.extend([c1, c2])
            
            # Merge
            total_pop = population + offspring
            
            # Sort
            fronts = self.fast_non_dominated_sort(total_pop)
            
            new_pop = []
            front_idx = 0
            
            while front_idx < len(fronts) and len(new_pop) + len(fronts[front_idx]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[front_idx])
                new_pop.extend(fronts[front_idx])
                front_idx += 1
                
            # Fill remaining
            if len(new_pop) < self.pop_size and front_idx < len(fronts):
                self.calculate_crowding_distance(fronts[front_idx])
                fronts[front_idx].sort(key=lambda x: x.crowding_dist, reverse=True) # Sort by dist descend
                
                needed = self.pop_size - len(new_pop)
                new_pop.extend(fronts[front_idx][:needed])
                
            population = new_pop
            
            # Stats
            best_z1 = min([p.objectives[0] for p in population])
            print(f"  Best Cost: {best_z1:,.0f}, Pop Size: {len(population)}")
            
        return population
