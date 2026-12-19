"""
Uninformed Search Algorithms for Medical Diagnosis
Implements: BFS, DLS, UCS, IDS
No heuristic knowledge - exhaustive exploration of medical state space.
"""

from collections import deque
from typing import Dict, List, Tuple, Set, Optional
import heapq


class MedicalStateGraph:
    """Represents the medical diagnosis state space as a graph."""
    
    def __init__(self):
        """Initialize an empty medical state graph."""
        self.graph: Dict[str, List[Tuple[str, float]]] = {}
        self.costs: Dict[str, float] = {}  # Node costs (test expenses)
    
    def add_edge(self, from_state: str, to_state: str, cost: float = 1.0):
        """
        Add directed edge from one state to another.
        
        Args:
            from_state: Starting state (symptom/disease)
            to_state: Destination state
            cost: Cost of transition (test time/expense)
        """
        if from_state not in self.graph:
            self.graph[from_state] = []
        self.graph[from_state].append((to_state, cost))
    
    def get_neighbors(self, state: str) -> List[Tuple[str, float]]:
        """Get neighbors and costs from a state."""
        return self.graph.get(state, [])
    
    def set_node_cost(self, node: str, cost: float):
        """Set the inherent cost of visiting a node."""
        self.costs[node] = cost
    
    def get_node_cost(self, node: str) -> float:
        """Get inherent cost of a node."""
        return self.costs.get(node, 0.0)


class BreadthFirstSearch:
    """
    Breadth-First Search (BFS) for medical diagnosis.
    Finds shortest path (in terms of steps) from symptoms to diagnosis.
    
    Characteristics:
    - Uninformed search (no heuristic)
    - Complete (finds solution if it exists)
    - Optimal for uniform cost (finds shortest path in steps)
    - Memory intensive (stores all frontier nodes)
    """
    
    def __init__(self, graph: MedicalStateGraph):
        """
        Initialize BFS.
        
        Args:
            graph: MedicalStateGraph instance
        """
        self.graph = graph
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """
        Perform BFS from start state to goal state.
        
        Args:
            start: Starting symptom/state
            goal: Target diagnosis/state
        
        Returns:
            Tuple of (path, total_cost) or (None, 0) if no solution
        """
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        queue = deque([(start, [start], 0.0)])
        visited = {start}
        
        while queue:
            current, path, cost = queue.popleft()
            self.nodes_expanded += 1
            
            for neighbor, edge_cost in self.graph.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    new_cost = cost + edge_cost
                    
                    if neighbor == goal:
                        self.path_cost = new_cost
                        return path + [neighbor], new_cost
                    
                    queue.append((neighbor, path + [neighbor], new_cost))
        
        return None, 0.0


class DepthLimitedSearch:
    """
    Depth-Limited Search (DLS) for medical diagnosis.
    Limits search depth to avoid infinite loops and memory issues.
    
    Characteristics:
    - Uninformed search
    - Not complete (may miss solution if depth limit too shallow)
    - Linear memory usage
    - Useful for very large state spaces
    """
    
    def __init__(self, graph: MedicalStateGraph, depth_limit: int = 10):
        """
        Initialize DLS.
        
        Args:
            graph: MedicalStateGraph instance
            depth_limit: Maximum search depth
        """
        self.graph = graph
        self.depth_limit = depth_limit
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def _dls_recursive(self, current: str, goal: str, depth: int, 
                       visited: Set[str], path: List[str], cost: float) -> Tuple[Optional[List[str]], float]:
        """Recursive DLS helper."""
        self.nodes_expanded += 1
        
        if current == goal:
            self.path_cost = cost
            return path, cost
        
        if depth == 0:
            return None, 0.0
        
        visited.add(current)
        
        for neighbor, edge_cost in self.graph.get_neighbors(current):
            if neighbor not in visited:
                result, result_cost = self._dls_recursive(
                    neighbor, goal, depth - 1,
                    visited.copy(), path + [neighbor], cost + edge_cost
                )
                if result is not None:
                    return result, result_cost
        
        return None, 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """Perform DLS."""
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        return self._dls_recursive(start, goal, self.depth_limit, set(), [start], 0.0)


class UniformCostSearch:
    """
    Uniform Cost Search (UCS) for medical diagnosis.
    Expands nodes in order of path cost - finds optimal (cheapest) path.
    
    Characteristics:
    - Uninformed search (but uses cost information)
    - Complete
    - Optimal (finds minimum cost path)
    - Better than BFS when costs vary significantly
    """
    
    def __init__(self, graph: MedicalStateGraph):
        """
        Initialize UCS.
        
        Args:
            graph: MedicalStateGraph instance
        """
        self.graph = graph
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """
        Perform UCS using priority queue.
        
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
        
        # Priority queue: (cost, path, current_node)
        frontier = [(0.0, [start], start)]
        visited = set()
        
        while frontier:
            cost, path, current = heapq.heappop(frontier)
            
            if current in visited:
                continue
            
            visited.add(current)
            self.nodes_expanded += 1
            
            if current == goal:
                self.path_cost = cost
                return path, cost
            
            for neighbor, edge_cost in self.graph.get_neighbors(current):
                if neighbor not in visited:
                    new_cost = cost + edge_cost
                    heapq.heappush(frontier, (new_cost, path + [neighbor], neighbor))
        
        return None, 0.0


class IterativeDeepeningSearch:
    """
    Iterative Deepening Search (IDS) for medical diagnosis.
    Combines BFS optimality with DLS memory efficiency.
    
    Characteristics:
    - Uninformed search
    - Complete
    - Optimal
    - Memory usage of DLS, time complexity of BFS
    """
    
    def __init__(self, graph: MedicalStateGraph, max_depth: int = 20):
        """
        Initialize IDS.
        
        Args:
            graph: MedicalStateGraph instance
            max_depth: Maximum depth to search
        """
        self.graph = graph
        self.max_depth = max_depth
        self.nodes_expanded = 0
        self.path_cost = 0.0
    
    def _dls_for_ids(self, current: str, goal: str, depth: int,
                     visited: Set[str], path: List[str], cost: float) -> Tuple[Optional[List[str]], float]:
        """DLS helper for IDS."""
        if current == goal:
            self.path_cost = cost
            return path, cost
        
        if depth == 0:
            return None, 0.0
        
        visited.add(current)
        
        for neighbor, edge_cost in self.graph.get_neighbors(current):
            if neighbor not in visited:
                self.nodes_expanded += 1
                result, result_cost = self._dls_for_ids(
                    neighbor, goal, depth - 1,
                    visited.copy(), path + [neighbor], cost + edge_cost
                )
                if result is not None:
                    return result, result_cost
        
        return None, 0.0
    
    def search(self, start: str, goal: str) -> Tuple[Optional[List[str]], float]:
        """Perform IDS."""
        self.nodes_expanded = 0
        self.path_cost = 0.0
        
        if start == goal:
            return [start], 0.0
        
        for depth in range(self.max_depth):
            result, cost = self._dls_for_ids(start, goal, depth, set(), [start], 0.0)
            if result is not None:
                return result, cost
        
        return None, 0.0


def create_sample_medical_graph() -> MedicalStateGraph:
    """Create sample medical diagnosis state graph for testing."""
    graph = MedicalStateGraph()
    
    # Symptom nodes (starting points)
    # Fever -> disease nodes
    graph.add_edge("fever_38C", "chest_xray", 2.0)      # Test cost
    graph.add_edge("fever_38C", "throat_culture", 1.5)
    graph.add_edge("fever_38C", "blood_test", 2.5)
    
    # Test results -> disease candidates
    graph.add_edge("chest_xray", "pneumonia", 1.0)      # Diagnosis cost
    graph.add_edge("chest_xray", "bronchitis", 0.8)
    
    graph.add_edge("throat_culture", "strep_throat", 0.5)
    graph.add_edge("throat_culture", "flu", 0.7)
    
    graph.add_edge("blood_test", "flu", 0.6)
    graph.add_edge("blood_test", "covid", 1.2)
    
    # Diagnostic confirmation
    graph.add_edge("pneumonia", "confirmed_pneumonia", 0.5)
    graph.add_edge("flu", "confirmed_flu", 0.3)
    graph.add_edge("covid", "confirmed_covid", 0.4)
    
    return graph


if __name__ == "__main__":
    # Test uninformed search algorithms
    graph = create_sample_medical_graph()
    
    print("=" * 60)
    print("UNINFORMED SEARCH - MEDICAL DIAGNOSIS")
    print("=" * 60)
    
    # BFS
    print("\nBreadth-First Search (BFS):")
    bfs = BreadthFirstSearch(graph)
    path, cost = bfs.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {bfs.nodes_expanded}")
    
    # DLS
    print("\nDepth-Limited Search (DLS, depth=5):")
    dls = DepthLimitedSearch(graph, depth_limit=5)
    path, cost = dls.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {dls.nodes_expanded}")
    
    # UCS
    print("\nUniform Cost Search (UCS):")
    ucs = UniformCostSearch(graph)
    path, cost = ucs.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {ucs.nodes_expanded}")
    
    # IDS
    print("\nIterative Deepening Search (IDS):")
    ids = IterativeDeepeningSearch(graph, max_depth=10)
    path, cost = ids.search("fever_38C", "confirmed_pneumonia")
    print(f"  Path: {' -> '.join(path) if path else 'None'}")
    print(f"  Cost: {cost:.2f}")
    print(f"  Nodes Expanded: {ids.nodes_expanded}")
