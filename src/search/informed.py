"""
Informed Search Algorithms for Medical Diagnosis
Implements: Greedy, Best-First, A*, IDA*
Uses heuristic knowledge to guide search efficiently.
"""

import heapq
from typing import Dict, List, Tuple, Callable, Optional, Set
from abc import ABC, abstractmethod


class Heuristic(ABC):
    """Abstract base class for diagnostic heuristics."""
    
    @abstractmethod
    def estimate(self, current: str, goal: str) -> float:
        """Estimate cost from current state to goal."""
        pass


class DiagnosticHeuristic(Heuristic):
    """
    Heuristic for medical diagnosis based on symptom-disease proximity.
    Returns estimated diagnostic cost based on domain knowledge.
    """
    
    # Pre-computed symptom-disease similarities (0.0 to 1.0)
    similarity_matrix = {
        ("fever_38C", "pneumonia"): 0.8,
        ("fever_38C", "flu"): 0.9,
        ("fever_38C", "bronchitis"): 0.7,
        ("fever_38C", "covid"): 0.75,
        ("fever_38C", "strep_throat"): 0.6,
        
        ("chest_xray", "pneumonia"): 0.95,
        ("chest_xray", "bronchitis"): 0.85,
        ("throat_culture", "strep_throat"): 0.95,
        ("blood_test", "flu"): 0.90,
        ("blood_test", "covid"): 0.92,
    }
    
    def estimate(self, current: str, goal: str) -> float:
        """
        Estimate remaining cost using symptom-disease similarity.
        
        Args:
            current: Current diagnostic state
            goal: Target diagnosis
        
        Returns:
            Heuristic value (lower = closer to goal)
        """
        if current == goal:
            return 0.0
        
        # Get similarity from matrix, default to moderate estimate
        similarity = self.similarity_matrix.get((current, goal), 0.5)
        
        # Convert similarity to cost estimate (inverse relationship)
        # Similarity 1.0 = cost 0.5, Similarity 0.0 = cost 2.0
        estimated_cost = 2.0 - (similarity * 1.5)
        
        return max(0.0, estimated_cost)


class GreedySearch:
    """
    Greedy Search for medical diagnosis.
    Expands node closest to goal (best heuristic value).
    
    Characteristics:
    - Informed search (uses heuristic)
    - Not complete (may miss solution)
    - Not optimal (may find suboptimal path)
    - Very fast (minimal search)
    """
    
    def __init__(self, graph: Dict[str, List[Tuple[str, float]]], 
                 heuristic: Heuristic):
        """
        Initialize Greedy Search.
        
        Args:
            graph: State graph (adjacency list)
            heuristic: Heuristic function
        """
        self.graph = graph
        self.heuristic = heuristic
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """
        Perform greedy search.
        
        Args:
            start: Starting state
            goal: Goal state
        
        Returns:
            Tuple of (path, total_cost)
        """
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        # Priority queue: (heuristic_value, path, current, cost)
        frontier = [(self.heuristic.estimate(start, goal), [start], start, 0.0)]
        visited = set()
        
        while frontier:
            h_val, path, current, cost = heapq.heappop(frontier)
            
            if current in visited:
                continue
            
            visited.add(current)
            self.nodes_expanded += 1
            
            if current == goal:
                self.path_cost = cost
                return path, cost
            
            for neighbor, edge_cost in self.graph.get(current, []):
                if neighbor not in visited:
                    new_cost = cost + edge_cost
                    h_estimate = self.heuristic.estimate(neighbor, goal)
                    heapq.heappush(frontier, (h_estimate, path + [neighbor], neighbor, new_cost))
        
        return None, 0.0


class BestFirstSearch:
    """
    Best-First Search for medical diagnosis.
    Similar to Greedy but with more flexibility in heuristic evaluation.
    """
    
    def __init__(self, graph: Dict[str, List[Tuple[str, float]]], 
                 heuristic: Heuristic):
        """Initialize Best-First Search."""
        self.graph = graph
        self.heuristic = heuristic
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """Perform best-first search."""
        return GreedySearch(self.graph, self.heuristic).search(start, goal)


class AStarSearch:
    """
    A* Search for medical diagnosis.
    Optimal and complete - expands nodes based on f(n) = g(n) + h(n).
    
    Characteristics:
    - Informed search (uses heuristic)
    - Complete (finds solution if it exists)
    - Optimal (finds best solution with admissible heuristic)
    - Balances path cost and future estimates
    """
    
    def __init__(self, graph: Dict[str, List[Tuple[str, float]]], 
                 heuristic: Heuristic):
        """
        Initialize A* Search.
        
        Args:
            graph: State graph
            heuristic: Admissible heuristic function
        """
        self.graph = graph
        self.heuristic = heuristic
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """
        Perform A* search.
        
        Args:
            start: Starting state
            goal: Goal state
        
        Returns:
            Tuple of (path, total_cost)
        """
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        # g(n) = cost from start, h(n) = heuristic estimate, f(n) = g(n) + h(n)
        g_scores = {start: 0.0}
        h_estimate = self.heuristic.estimate(start, goal)
        f_scores = {start: h_estimate}
        
        # Priority queue: (f_score, path, current)
        frontier = [(h_estimate, [start], start)]
        visited = set()
        
        while frontier:
            f_val, path, current = heapq.heappop(frontier)
            
            if current in visited:
                continue
            
            visited.add(current)
            self.nodes_expanded += 1
            current_g = g_scores[current]
            
            if current == goal:
                self.path_cost = current_g
                return path, current_g
            
            for neighbor, edge_cost in self.graph.get(current, []):
                if neighbor not in visited:
                    new_g = current_g + edge_cost
                    
                    # Only process if this path is better
                    if neighbor not in g_scores or new_g < g_scores[neighbor]:
                        g_scores[neighbor] = new_g
                        h_estimate = self.heuristic.estimate(neighbor, goal)
                        f_score = new_g + h_estimate
                        f_scores[neighbor] = f_score
                        heapq.heappush(frontier, (f_score, path + [neighbor], neighbor))
        
        return None, 0.0


class IterativeDeepeningAStar:
    """
    Iterative Deepening A* (IDA*) for medical diagnosis.
    Memory-efficient version of A* using iterative deepening.
    
    Characteristics:
    - Informed search
    - Complete
    - Optimal
    - Memory usage of DLS, optimality of A*
    """
    
    def __init__(self, graph: Dict[str, List[Tuple[str, float]]], 
                 heuristic: Heuristic):
        """Initialize IDA*."""
        self.graph = graph
        self.heuristic = heuristic
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def _search(self, path: List[str], g: float, threshold: float, 
                goal: str) -> Tuple[Optional[List[str]], float, float]:
        """
        Recursive search with f-limit.
        
        Returns:
            Tuple of (path, cost, min_exceeding_f)
        """
        current = path[-1]
        f = g + self.heuristic.estimate(current, goal)
        
        if f > threshold:
            return None, 0.0, f
        
        self.nodes_expanded += 1
        
        if current == goal:
            self.path_cost = g
            return path, g, threshold
        
        min_threshold = float('inf')
        
        for neighbor, edge_cost in self.graph.get(current, []):
            if neighbor not in path:  # Avoid cycles
                result, cost, new_threshold = self._search(
                    path + [neighbor], g + edge_cost, threshold, goal
                )
                
                if result is not None:
                    return result, cost, threshold
                
                min_threshold = min(min_threshold, new_threshold)
        
        return None, 0.0, min_threshold
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """Perform IDA* search."""
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        threshold = self.heuristic.estimate(start, goal)
        path = [start]
        
        while threshold != float('inf'):
            result, cost, new_threshold = self._search(path, 0.0, threshold, goal)
            
            if result is not None:
                return result, cost
            
            threshold = new_threshold
        
        return None, 0.0


def create_state_graph() -> Dict[str, List[Tuple[str, float]]]:
    """Create sample medical state graph for testing."""
    return {
        "fever_38C": [("chest_xray", 2.0), ("throat_culture", 1.5), ("blood_test", 2.5)],
        "chest_xray": [("pneumonia", 1.0), ("bronchitis", 0.8)],
        "throat_culture": [("strep_throat", 0.5), ("flu", 0.7)],
        "blood_test": [("flu", 0.6), ("covid", 1.2)],
        "pneumonia": [("confirmed_pneumonia", 0.5)],
        "flu": [("confirmed_flu", 0.3)],
        "covid": [("confirmed_covid", 0.4)],
        "strep_throat": [("confirmed_strep", 0.6)],
        "bronchitis": [("confirmed_bronchitis", 0.5)],
    }


if __name__ == "__main__":
    graph = create_state_graph()
    heuristic = DiagnosticHeuristic()
    
    print("=" * 60)
    print("INFORMED SEARCH - MEDICAL DIAGNOSIS")
    print("=" * 60)
    
    # Greedy
    print("\nGreedy Search:")
    greedy = GreedySearch(graph, heuristic)
    path, cost = greedy.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {greedy.nodes_expanded}")
    
    # Best-First
    print("\nBest-First Search:")
    best_first = BestFirstSearch(graph, heuristic)
    path, cost = best_first.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {best_first.nodes_expanded}")
    
    # A*
    print("\nA* Search:")
    astar = AStarSearch(graph, heuristic)
    path, cost = astar.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {astar.nodes_expanded}")
    
    # IDA*
    print("\nIterative Deepening A* (IDA*):")
    ida_star = IterativeDeepeningAStar(graph, heuristic)
    path, cost = ida_star.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {ida_star.nodes_expanded}")
