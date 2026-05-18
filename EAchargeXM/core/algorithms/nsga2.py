"""Custom NSGA-II — verbatim port from src/nsga2_custom.py.

The repair contract preserved: ``evaluate()`` calls
``problem.model.evaluate`` directly so the in-place mutation of
``ind.c`` (capacity repair) is visible to the population.
"""

import random
from typing import Callable, Optional

import numpy as np

from core import config as cfg


class Individual:
    def __init__(self, x, c):
        self.x = x
        self.c = c
        self.objectives = [1e12, 1e12]
        self.rank = -1
        self.crowding_dist = 0.0


class CustomNSGA2:
    def __init__(self, problem, pop_size=150, n_gen=80,
                 crossover_prob=0.9, mutation_prob=0.1,
                 progress_cb: Optional[Callable[[int, int, float], None]] = None):
        self.problem = problem
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.progress_cb = progress_cb
        # Pull min-piles from RunConfig if available, fall back to module default.
        if hasattr(problem, "model") and hasattr(problem.model, "cfg"):
            self._min_piles = problem.model.cfg.min_piles_per_station
        else:
            self._min_piles = cfg.MIN_PILES_PER_STATION

    # ------------------------------------------------------------------
    def initialize_population(self):
        pop = []
        for _ in range(self.pop_size):
            x = np.random.randint(0, 2, self.problem.n_candidates)
            max_piles = int(self.problem.xu[self.problem.n_candidates])
            c = np.random.randint(0, max_piles + 1, self.problem.n_candidates)
            min_piles = self._min_piles
            for i in range(len(x)):
                if x[i] == 0:
                    c[i] = 0
                elif c[i] < min_piles:
                    c[i] = np.random.randint(min_piles, max_piles + 1)
            ind = Individual(x, c)
            self.evaluate(ind)
            pop.append(ind)
        return pop

    def evaluate(self, ind):
        if hasattr(self.problem, "model"):
            z1, z2 = self.problem.model.evaluate(ind.x, ind.c)
            ind.objectives = [z1, z2]
        else:
            full_vec = np.concatenate([ind.x, ind.c])
            out = {}
            self.problem._evaluate(full_vec, out)
            ind.objectives = out["F"]

    # ------------------------------------------------------------------
    def fast_non_dominated_sort(self, population):
        fronts = [[]]
        for p in population:
            p.domination_count = 0
            p.dominated_solutions = []
            for q in population:
                dominate_p_q = (
                    p.objectives[0] <= q.objectives[0]
                    and p.objectives[1] <= q.objectives[1]
                ) and (
                    p.objectives[0] < q.objectives[0]
                    or p.objectives[1] < q.objectives[1]
                )
                dominate_q_p = (
                    q.objectives[0] <= p.objectives[0]
                    and q.objectives[1] <= p.objectives[1]
                ) and (
                    q.objectives[0] < p.objectives[0]
                    or q.objectives[1] < p.objectives[1]
                )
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
            if next_front:
                fronts.append(next_front)
            else:
                break
        return fronts

    def calculate_crowding_distance(self, front):
        if not front:
            return
        l = len(front)
        for p in front:
            p.crowding_dist = 0
        n_obj = len(front[0].objectives)
        for m in range(n_obj):
            front.sort(key=lambda x: x.objectives[m])
            front[0].crowding_dist = float("inf")
            front[-1].crowding_dist = float("inf")
            obj_min = front[0].objectives[m]
            obj_max = front[-1].objectives[m]
            if obj_max == obj_min:
                continue
            for i in range(1, l - 1):
                front[i].crowding_dist += (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / (obj_max - obj_min)

    def tournament_selection(self, population):
        a, b = random.sample(population, 2)
        if a.rank < b.rank:
            return a
        if b.rank < a.rank:
            return b
        return a if a.crowding_dist > b.crowding_dist else b

    def crossover(self, p1, p2):
        c1_x, c2_x = p1.x.copy(), p2.x.copy()
        mask = np.random.rand(len(c1_x)) < 0.5
        c1_x[mask], c2_x[mask] = c2_x[mask], c1_x[mask]
        c1_c, c2_c = p1.c.copy(), p2.c.copy()
        mask_c = np.random.rand(len(c1_c)) < 0.5
        c1_c[mask_c], c2_c[mask_c] = c2_c[mask_c], c1_c[mask_c]
        return Individual(c1_x, c1_c), Individual(c2_x, c2_c)

    def mutation(self, ind):
        x_mut_mask = np.random.rand(len(ind.x)) < (1.0 / len(ind.x))
        ind.x[x_mut_mask] = 1 - ind.x[x_mut_mask]
        c_mut_mask = np.random.rand(len(ind.c)) < (1.0 / len(ind.c))
        max_piles = int(self.problem.xu[self.problem.n_candidates])
        min_piles = self._min_piles
        noise = np.random.randint(-2, 3, size=len(ind.c))
        ind.c[c_mut_mask] += noise[c_mut_mask]
        ind.c = np.clip(ind.c, 0, max_piles)
        for i in range(len(ind.x)):
            if ind.x[i] == 0:
                ind.c[i] = 0
            elif ind.c[i] < min_piles:
                ind.c[i] = min_piles

    # ------------------------------------------------------------------
    def solve(self):
        population = self.initialize_population()
        self.fast_non_dominated_sort(population)

        for gen in range(self.n_gen):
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

            total_pop = population + offspring
            fronts = self.fast_non_dominated_sort(total_pop)

            new_pop = []
            front_idx = 0
            while front_idx < len(fronts) and len(new_pop) + len(fronts[front_idx]) <= self.pop_size:
                self.calculate_crowding_distance(fronts[front_idx])
                new_pop.extend(fronts[front_idx])
                front_idx += 1
            if len(new_pop) < self.pop_size and front_idx < len(fronts):
                self.calculate_crowding_distance(fronts[front_idx])
                fronts[front_idx].sort(key=lambda x: x.crowding_dist, reverse=True)
                needed = self.pop_size - len(new_pop)
                new_pop.extend(fronts[front_idx][:needed])
            population = new_pop

            best_z1 = min(p.objectives[0] for p in population)
            if self.progress_cb:
                self.progress_cb(gen + 1, self.n_gen, best_z1)

        return population
