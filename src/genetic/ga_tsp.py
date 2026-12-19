"""
Genetic Algorithm for Traveling Salesperson Problem (TSP)
Applied to: Optimal diagnostic lab/referral routing for patients
"""

import random
from typing import List, Tuple, Dict, Callable
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class Location:
    """Represents a diagnostic location (lab, specialist, hospital)."""
    name: str
    x: float
    y: float
    
    def distance_to(self, other: 'Location') -> float:
        """Calculate Euclidean distance to another location."""
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2) ** 0.5


class TSPRoute:
    """Represents a traveling route visiting multiple diagnostic locations."""
    
    def __init__(self, locations: List[int], distance_matrix: List[List[float]]):
        """
        Initialize route.
        
        Args:
            locations: Indices of locations in route order
            distance_matrix: Pre-computed distances between all locations
        """
        self.locations = locations
        self.distance_matrix = distance_matrix
        self.total_distance = self._calculate_distance()
        self.fitness = 1.0 / (self.total_distance + 1.0)  # Inverse distance
    
    def _calculate_distance(self) -> float:
        """Calculate total route distance."""
        total = 0.0
        for i in range(len(self.locations)):
            from_idx = self.locations[i]
            to_idx = self.locations[(i + 1) % len(self.locations)]
            total += self.distance_matrix[from_idx][to_idx]
        return total
    
    def __str__(self):
        return f"Route{self.locations}:Distance={self.total_distance:.2f}"
    
    def __repr__(self):
        return self.__str__()


class GeneticAlgorithm:
    """
    Genetic Algorithm for TSP (Diagnostic Routing).
    
    Components:
    - Chromosome: Permutation of locations
    - Fitness: 1 / total_distance
    - Selection: Tournament selection
    - Crossover: Order Crossover (OX)
    - Mutation: Swap mutation
    """
    
    def __init__(self, num_locations: int, distance_matrix: List[List[float]],
                 population_size: int = 50, generations: int = 200,
                 mutation_rate: float = 0.02, elitism_rate: float = 0.1):
        """
        Initialize Genetic Algorithm.
        
        Args:
            num_locations: Number of locations to visit
            distance_matrix: Pre-computed distances
            population_size: Size of population
            generations: Number of generations to run
            mutation_rate: Probability of mutation per gene
            elitism_rate: Fraction of best individuals to preserve
        """
        self.num_locations = num_locations
        self.distance_matrix = distance_matrix
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elitism_rate = elitism_rate
        self.population = []
        self.best_route = None
        self.generation_best_fitness = []
    
    def _create_random_route(self) -> TSPRoute:
        """Create random route."""
        locations = list(range(self.num_locations))
        random.shuffle(locations)
        return TSPRoute(locations, self.distance_matrix)
    
    def _initialize_population(self):
        """Initialize population with random routes."""
        self.population = [self._create_random_route() for _ in range(self.population_size)]
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        self.best_route = self.population[0]
    
    def _tournament_selection(self, tournament_size: int = 3) -> TSPRoute:
        """
        Tournament selection.
        
        Args:
            tournament_size: Number of individuals in tournament
        
        Returns:
            Selected route
        """
        tournament = random.sample(self.population, tournament_size)
        return max(tournament, key=lambda x: x.fitness)
    
    def _order_crossover(self, parent1: TSPRoute, parent2: TSPRoute) -> TSPRoute:
        """
        Order Crossover (OX) for TSP.
        
        Preserves relative order of cities.
        
        Args:
            parent1: First parent route
            parent2: Second parent route
        
        Returns:
            Child route
        """
        size = len(parent1.locations)
        
        # Select crossover points
        point1 = random.randint(0, size - 1)
        point2 = random.randint(0, size - 1)
        
        if point1 > point2:
            point1, point2 = point2, point1
        
        # Child gets segment from parent1
        child_route = [None] * size
        child_route[point1:point2] = parent1.locations[point1:point2]
        
        # Fill remaining from parent2 (maintaining order)
        p2_idx = 0
        for i in range(size):
            if child_route[i] is None:
                while parent2.locations[p2_idx] in child_route:
                    p2_idx += 1
                child_route[i] = parent2.locations[p2_idx]
                p2_idx += 1
        
        return TSPRoute(child_route, self.distance_matrix)
    
    def _swap_mutation(self, route: TSPRoute) -> TSPRoute:
        """
        Swap mutation - swap two random cities.
        
        Args:
            route: Route to mutate
        
        Returns:
            Mutated route
        """
        new_route = route.locations.copy()
        
        if random.random() < self.mutation_rate:
            # Swap two random positions
            idx1 = random.randint(0, len(new_route) - 1)
            idx2 = random.randint(0, len(new_route) - 1)
            new_route[idx1], new_route[idx2] = new_route[idx2], new_route[idx1]
        
        return TSPRoute(new_route, self.distance_matrix)
    
    def _create_offspring(self) -> List[TSPRoute]:
        """Create offspring through crossover and mutation."""
        offspring = []
        num_offspring = int(self.population_size * (1 - self.elitism_rate))
        
        for _ in range(num_offspring):
            parent1 = self._tournament_selection()
            parent2 = self._tournament_selection()
            
            # Crossover
            child = self._order_crossover(parent1, parent2)
            
            # Mutation
            child = self._swap_mutation(child)
            
            offspring.append(child)
        
        return offspring
    
    def _select_survivors(self, offspring: List[TSPRoute]):
        """
        Select survivors for next generation (elitism + offspring).
        
        Args:
            offspring: New offspring population
        """
        # Keep best individuals (elitism)
        num_elite = int(self.population_size * self.elitism_rate)
        elite = sorted(self.population, key=lambda x: x.fitness, reverse=True)[:num_elite]
        
        # Combine elite + offspring
        all_individuals = elite + offspring
        
        # Sort by fitness
        all_individuals.sort(key=lambda x: x.fitness, reverse=True)
        
        # Keep best population_size individuals
        self.population = all_individuals[:self.population_size]
    
    def run(self) -> Tuple[TSPRoute, List[float]]:
        """
        Run genetic algorithm.
        
        Returns:
            Tuple of (best_route, fitness_history)
        """
        self._initialize_population()
        self.generation_best_fitness = []
        
        for generation in range(self.generations):
            # Create offspring
            offspring = self._create_offspring()
            
            # Select survivors
            self._select_survivors(offspring)
            
            # Track best fitness
            best = max(self.population, key=lambda x: x.fitness)
            self.generation_best_fitness.append(best.fitness)
            
            if best.total_distance < self.best_route.total_distance:
                self.best_route = best
            
            # Optional: Print progress
            if (generation + 1) % 50 == 0:
                print(f"  Gen {generation + 1}: Best Distance = {self.best_route.total_distance:.2f}")
        
        return self.best_route, self.generation_best_fitness


def create_distance_matrix(locations: List[Location]) -> List[List[float]]:
    """
    Create distance matrix for set of locations.
    
    Args:
        locations: List of Location objects
    
    Returns:
        Distance matrix (2D list)
    """
    n = len(locations)
    matrix = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = locations[i].distance_to(locations[j])
    
    return matrix


def create_sample_diagnostic_locations() -> Tuple[List[Location], List[List[float]]]:
    """Create sample diagnostic locations (labs, specialists, etc.)."""
    locations = [
        Location("Lab_A", 0, 0),
        Location("Lab_B", 10, 5),
        Location("Lab_C", 20, 2),
        Location("Specialist_1", 15, 15),
        Location("Hospital", 5, 20),
        Location("Imaging_Center", 25, 10),
    ]
    
    distance_matrix = create_distance_matrix(locations)
    return locations, distance_matrix


if __name__ == "__main__":
    print("=" * 60)
    print("GENETIC ALGORITHM - DIAGNOSTIC ROUTING (TSP)")
    print("=" * 60)
    
    locations, distance_matrix = create_sample_diagnostic_locations()
    
    print("\nLocations to visit:")
    for i, loc in enumerate(locations):
        print(f"  {i}: {loc.name} at ({loc.x}, {loc.y})")
    
    # Run GA
    print("\nRunning Genetic Algorithm...")
    ga = GeneticAlgorithm(
        num_locations=len(locations),
        distance_matrix=distance_matrix,
        population_size=50,
        generations=200,
        mutation_rate=0.02,
        elitism_rate=0.1
    )
    
    best_route, fitness_history = ga.run()
    
    print(f"\nBest Route Found:")
    print(f"  Order: {' -> '.join(str(i) for i in best_route.locations)}")
    print(f"  Distance: {best_route.total_distance:.2f}")
    print(f"  Fitness: {best_route.fitness:.4f}")
    
    # Print route with location names
    route_names = ' -> '.join(locations[i].name for i in best_route.locations)
    print(f"  Route: {route_names}")
    
    print(f"\nInitial Best Distance: {1.0 / fitness_history[0] - 1:.2f}")
    print(f"Final Best Distance: {best_route.total_distance:.2f}")
    print(f"Improvement: {((1.0 / fitness_history[0] - 1) - best_route.total_distance) / (1.0 / fitness_history[0] - 1) * 100:.1f}%")
