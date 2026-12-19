"""
Local Search Algorithms for Medical Optimization
Implements: Hill Climbing (variants), Simulated Annealing concepts
Used for optimizing treatment plans and resource allocation.
"""

import random
from typing import Dict, List, Tuple, Callable, Set
from copy import deepcopy


class TreatmentPlan:
    """Represents a treatment plan with associated effectiveness score."""
    
    def __init__(self, treatments: List[str], effectiveness: float = 0.0):
        """
        Initialize treatment plan.
        
        Args:
            treatments: List of treatment identifiers
            effectiveness: Effectiveness score (0-100)
        """
        self.treatments = treatments
        self.effectiveness = effectiveness
    
    def __str__(self):
        return f"Plan{self.treatments}:Eff{self.effectiveness:.1f}"
    
    def __repr__(self):
        return self.__str__()


class HillClimbing:
    """
    Hill Climbing for medical treatment optimization.
    Finds local maximum by always choosing better neighbor.
    
    Characteristics:
    - Local search (doesn't explore entire space)
    - Fast (greedy expansion)
    - Gets stuck in local maxima
    - Linear memory usage
    """
    
    def __init__(self, evaluate_func: Callable[[List[str]], float],
                 get_neighbors_func: Callable[[List[str]], List[List[str]]]):
        """
        Initialize Hill Climbing.
        
        Args:
            evaluate_func: Function that scores a treatment plan (0-100)
            get_neighbors_func: Function that returns neighboring plans
        """
        self.evaluate = evaluate_func
        self.get_neighbors = get_neighbors_func
        self.iterations = 0
        self.plateaus_encountered = 0
    
    def search(self, initial_plan: List[str], max_iterations: int = 100) -> TreatmentPlan:
        """
        Perform hill climbing.
        
        Args:
            initial_plan: Starting treatment plan
            max_iterations: Maximum iterations before stopping
        
        Returns:
            Best treatment plan found
        """
        self.iterations = 0
        self.plateaus_encountered = 0
        
        current_plan = initial_plan
        current_score = self.evaluate(current_plan)
        
        for _ in range(max_iterations):
            self.iterations += 1
            
            # Get neighbors
            neighbors = self.get_neighbors(current_plan)
            
            # Find best neighbor
            best_neighbor = None
            best_score = current_score
            
            for neighbor in neighbors:
                score = self.evaluate(neighbor)
                if score > best_score:
                    best_neighbor = neighbor
                    best_score = score
            
            # If no better neighbor found, we're at local max
            if best_neighbor is None:
                self.plateaus_encountered += 1
                break
            
            current_plan = best_neighbor
            current_score = best_score
        
        return TreatmentPlan(current_plan, current_score)


class SteepestAscentHillClimbing:
    """
    Steepest Ascent Hill Climbing (Gradient Ascent).
    Evaluates all neighbors and chooses steepest improvement.
    
    More thorough than simple Hill Climbing but slower.
    """
    
    def __init__(self, evaluate_func: Callable[[List[str]], float],
                 get_neighbors_func: Callable[[List[str]], List[List[str]]]):
        """Initialize Steepest Ascent Hill Climbing."""
        self.evaluate = evaluate_func
        self.get_neighbors = get_neighbors_func
        self.iterations = 0
        self.evaluations = 0
    
    def search(self, initial_plan: List[str], max_iterations: int = 100) -> TreatmentPlan:
        """Perform steepest ascent hill climbing."""
        self.iterations = 0
        self.evaluations = 0
        
        current_plan = initial_plan
        current_score = self.evaluate(current_plan)
        self.evaluations += 1
        
        for _ in range(max_iterations):
            self.iterations += 1
            
            neighbors = self.get_neighbors(current_plan)
            neighbor_scores = [(neighbor, self.evaluate(neighbor)) for neighbor in neighbors]
            self.evaluations += len(neighbors)
            
            # Find neighbor with maximum improvement
            best_neighbor, best_score = max(neighbor_scores, key=lambda x: x[1])
            
            if best_score <= current_score:
                break  # No improvement possible
            
            current_plan = best_neighbor
            current_score = best_score
        
        return TreatmentPlan(current_plan, current_score)


class RandomRestartHillClimbing:
    """
    Random Restart Hill Climbing.
    Runs hill climbing multiple times from random starting points.
    
    Characteristics:
    - Better chance of finding global maximum
    - More computationally expensive
    - Useful when multiple local maxima exist
    """
    
    def __init__(self, evaluate_func: Callable[[List[str]], float],
                 get_neighbors_func: Callable[[List[str]], List[List[str]]],
                 generate_random_func: Callable[[], List[str]]):
        """
        Initialize Random Restart Hill Climbing.
        
        Args:
            evaluate_func: Scoring function
            get_neighbors_func: Neighbor generation function
            generate_random_func: Function to generate random initial plan
        """
        self.evaluate = evaluate_func
        self.get_neighbors = get_neighbors_func
        self.generate_random = generate_random_func
        self.total_iterations = 0
    
    def search(self, num_restarts: int = 5, max_iterations: int = 50) -> TreatmentPlan:
        """
        Perform random restart hill climbing.
        
        Args:
            num_restarts: Number of random starting points
            max_iterations: Max iterations per restart
        
        Returns:
            Best treatment plan found across all restarts
        """
        self.total_iterations = 0
        best_overall = None
        best_score = -1
        
        hc = HillClimbing(self.evaluate, self.get_neighbors)
        
        for restart in range(num_restarts):
            initial = self.generate_random()
            result = hc.search(initial, max_iterations)
            self.total_iterations += hc.iterations
            
            if result.effectiveness > best_score:
                best_score = result.effectiveness
                best_overall = result
        
        return best_overall


class FirstChoiceHillClimbing:
    """
    First-Choice Hill Climbing.
    Accepts first neighbor that improves score (doesn't evaluate all).
    
    Trade-off between simple HC and steepest ascent.
    """
    
    def __init__(self, evaluate_func: Callable[[List[str]], float],
                 get_neighbors_func: Callable[[List[str]], List[List[str]]]):
        """Initialize First-Choice Hill Climbing."""
        self.evaluate = evaluate_func
        self.get_neighbors = get_neighbors_func
        self.iterations = 0
        self.evaluations = 0
    
    def search(self, initial_plan: List[str], max_iterations: int = 100) -> TreatmentPlan:
        """Perform first-choice hill climbing."""
        self.iterations = 0
        self.evaluations = 0
        
        current_plan = initial_plan
        current_score = self.evaluate(current_plan)
        self.evaluations += 1
        
        for _ in range(max_iterations):
            self.iterations += 1
            
            neighbors = self.get_neighbors(current_plan)
            improved = False
            
            for neighbor in neighbors:
                score = self.evaluate(neighbor)
                self.evaluations += 1
                
                if score > current_score:
                    current_plan = neighbor
                    current_score = score
                    improved = True
                    break  # Accept first improvement
            
            if not improved:
                break
        
        return TreatmentPlan(current_plan, current_score)


class StochasticHillClimbing:
    """
    Stochastic Hill Climbing.
    Randomly moves to neighbors with probability based on quality.
    
    Can escape some local minima through randomness.
    """
    
    def __init__(self, evaluate_func: Callable[[List[str]], float],
                 get_neighbors_func: Callable[[List[str]], List[List[str]]],
                 temperature: float = 1.0):
        """
        Initialize Stochastic Hill Climbing.
        
        Args:
            evaluate_func: Scoring function
            get_neighbors_func: Neighbor generation function
            temperature: Softmax temperature (higher = more random)
        """
        self.evaluate = evaluate_func
        self.get_neighbors = get_neighbors_func
        self.temperature = temperature
        self.iterations = 0
    
    def search(self, initial_plan: List[str], max_iterations: int = 100) -> TreatmentPlan:
        """Perform stochastic hill climbing."""
        self.iterations = 0
        
        current_plan = initial_plan
        current_score = self.evaluate(current_plan)
        
        for _ in range(max_iterations):
            self.iterations += 1
            
            neighbors = self.get_neighbors(current_plan)
            neighbor_scores = [(neighbor, self.evaluate(neighbor)) for neighbor in neighbors]
            
            # Compute selection probabilities based on scores
            scores = [score for _, score in neighbor_scores]
            max_score = max(scores)
            
            # Avoid overflow in exp computation
            probs = []
            for _, score in neighbor_scores:
                exp_val = (score - max_score) / self.temperature
                probs.append(exp_val)
            
            # Normalize to probabilities
            total = sum(exp_val for exp_val in probs)
            if total > 0:
                probs = [p / total for p in probs]
            else:
                probs = [1.0 / len(probs)] * len(probs)
            
            # Select neighbor probabilistically
            choice_idx = random.choices(range(len(neighbors)), weights=probs)[0]
            next_plan = neighbors[choice_idx]
            next_score = neighbor_scores[choice_idx][1]
            
            # Accept if better (with high probability) or worse (with low probability)
            if next_score > current_score or random.random() < 0.1:
                current_plan = next_plan
                current_score = next_score
        
        return TreatmentPlan(current_plan, current_score)


# Example treatment plan evaluation
def example_treatment_evaluator(treatments: List[str]) -> float:
    """
    Example evaluation function for treatment plans.
    Returns effectiveness score 0-100.
    """
    # Simulate effectiveness based on treatment combinations
    base_score = 50.0
    
    beneficial = {"antibiotic": 20, "rest": 10, "fluids": 15}
    harmful = {"alcohol": -15, "exercise": -10}
    
    for treatment in treatments:
        base_score += beneficial.get(treatment, 0)
        base_score += harmful.get(treatment, 0)
    
    # Penalize duplicate treatments
    if len(treatments) != len(set(treatments)):
        base_score -= 10 * (len(treatments) - len(set(treatments)))
    
    return max(0, min(100, base_score))


def example_neighbor_generator(plan: List[str]) -> List[List[str]]:
    """
    Example neighbor generation for treatment plans.
    Creates neighboring plans by adding/removing/swapping treatments.
    """
    neighbors = []
    all_treatments = ["antibiotic", "rest", "fluids", "acetaminophen", "ibuprofen"]
    
    # Add a treatment
    for treatment in all_treatments:
        if treatment not in plan:
            neighbors.append(plan + [treatment])
    
    # Remove a treatment
    for i in range(len(plan)):
        neighbors.append(plan[:i] + plan[i+1:])
    
    return neighbors


if __name__ == "__main__":
    print("=" * 60)
    print("LOCAL SEARCH - MEDICAL TREATMENT OPTIMIZATION")
    print("=" * 60)
    
    initial_plan = ["rest", "fluids"]
    
    # Hill Climbing
    print("\nSimple Hill Climbing:")
    hc = HillClimbing(example_treatment_evaluator, example_neighbor_generator)
    result = hc.search(initial_plan, max_iterations=20)
    print(f"  Best Plan: {result.treatments}")
    print(f"  Effectiveness: {result.effectiveness:.1f}")
    print(f"  Iterations: {hc.iterations}")
    
    # Steepest Ascent
    print("\nSteepest Ascent Hill Climbing:")
    sahc = SteepestAscentHillClimbing(example_treatment_evaluator, example_neighbor_generator)
    result = sahc.search(initial_plan, max_iterations=20)
    print(f"  Best Plan: {result.treatments}")
    print(f"  Effectiveness: {result.effectiveness:.1f}")
    print(f"  Iterations: {sahc.iterations}, Evaluations: {sahc.evaluations}")
    
    # Random Restart
    print("\nRandom Restart Hill Climbing:")
    rrhc = RandomRestartHillClimbing(
        example_treatment_evaluator,
        example_neighbor_generator,
        lambda: [random.choice(["rest", "fluids", "antibiotic"])]
    )
    result = rrhc.search(num_restarts=3, max_iterations=20)
    print(f"  Best Plan: {result.treatments}")
    print(f"  Effectiveness: {result.effectiveness:.1f}")
    print(f"  Total Iterations: {rrhc.total_iterations}")
