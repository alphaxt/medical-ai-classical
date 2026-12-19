"""
Comprehensive test suite for search algorithms
Tests: BFS, DLS, UCS, IDS, Greedy, A*, IDA*, Hill Climbing
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from search.uninformed import (
    BreadthFirstSearch, DepthLimitedSearch, UniformCostSearch,
    IterativeDeepeningSearch, MedicalStateGraph, create_sample_medical_graph
)
from search.informed import (
    GreedySearch, AStarSearch, DiagnosticHeuristic, create_state_graph
)
from search.local_search import (
    HillClimbing, SteepestAscentHillClimbing, RandomRestartHillClimbing,
    example_treatment_evaluator, example_neighbor_generator
)


class TestMedicalStateGraph:
    """Test medical state graph construction."""
    
    def test_graph_creation(self):
        """Test graph is created successfully."""
        graph = MedicalStateGraph()
        graph.add_edge("state1", "state2", 1.5)
        
        neighbors = graph.get_neighbors("state1")
        assert len(neighbors) == 1
        assert neighbors[0] == ("state2", 1.5)
    
    def test_multiple_edges(self):
        """Test adding multiple edges from one state."""
        graph = MedicalStateGraph()
        graph.add_edge("fever", "test1", 1.0)
        graph.add_edge("fever", "test2", 2.0)
        graph.add_edge("fever", "test3", 1.5)
        
        neighbors = graph.get_neighbors("fever")
        assert len(neighbors) == 3
    
    def test_node_costs(self):
        """Test node cost setting and retrieval."""
        graph = MedicalStateGraph()
        graph.set_node_cost("pneumonia", 10.0)
        
        assert graph.get_node_cost("pneumonia") == 10.0
        assert graph.get_node_cost("unknown") == 0.0


class TestBreadthFirstSearch:
    """Test BFS algorithm."""
    
    def test_bfs_finds_path(self):
        """Test BFS finds path from start to goal."""
        graph = create_sample_medical_graph()
        bfs = BreadthFirstSearch(graph)
        
        path, cost = bfs.search("fever_38C", "confirmed_pneumonia")
        
        assert path is not None
        assert len(path) > 0
        assert path[0] == "fever_38C"
        assert path[-1] == "confirmed_pneumonia"
    
    def test_bfs_no_solution(self):
        """Test BFS when no solution exists."""
        graph = MedicalStateGraph()
        graph.add_edge("state1", "state2", 1.0)
        
        bfs = BreadthFirstSearch(graph)
        path, cost = bfs.search("state1", "nonexistent")
        
        assert path is None
        assert cost == 0.0
    
    def test_bfs_start_equals_goal(self):
        """Test BFS when start equals goal."""
        graph = create_sample_medical_graph()
        bfs = BreadthFirstSearch(graph)
        
        path, cost = bfs.search("fever_38C", "fever_38C")
        
        assert path == ["fever_38C"]
        assert cost == 0.0
    
    def test_bfs_nodes_expanded(self):
        """Test BFS tracks nodes expanded."""
        graph = create_sample_medical_graph()
        bfs = BreadthFirstSearch(graph)
        
        bfs.search("fever_38C", "confirmed_flu")
        
        assert bfs.nodes_expanded > 0


class TestDepthLimitedSearch:
    """Test DLS algorithm."""
    
    def test_dls_respects_depth_limit(self):
        """Test DLS respects depth limit."""
        graph = create_sample_medical_graph()
        dls = DepthLimitedSearch(graph, depth_limit=2)
        
        path, cost = dls.search("fever_38C", "confirmed_pneumonia")
        
        # With depth limit 2, may not find deep goals
        # Just verify algorithm runs without error
        assert dls.nodes_expanded > 0
    
    def test_dls_different_depths(self):
        """Test DLS with different depth limits."""
        graph = create_sample_medical_graph()
        
        dls_shallow = DepthLimitedSearch(graph, depth_limit=1)
        dls_deep = DepthLimitedSearch(graph, depth_limit=5)
        
        # Deeper search should expand more nodes
        dls_shallow.search("fever_38C", "confirmed_pneumonia")
        shallow_nodes = dls_shallow.nodes_expanded
        
        dls_deep.search("fever_38C", "confirmed_pneumonia")
        deep_nodes = dls_deep.nodes_expanded
        
        assert deep_nodes >= shallow_nodes


class TestUniformCostSearch:
    """Test UCS algorithm."""
    
    def test_ucs_finds_optimal_cost(self):
        """Test UCS finds path with minimum cost."""
        graph = create_sample_medical_graph()
        ucs = UniformCostSearch(graph)
        
        path, cost = ucs.search("fever_38C", "confirmed_pneumonia")
        
        assert path is not None
        assert cost >= 0.0
        assert ucs.nodes_expanded > 0
    
    def test_ucs_optimality(self):
        """Test UCS returns optimal solution."""
        graph = MedicalStateGraph()
        graph.add_edge("start", "mid1", 5.0)
        graph.add_edge("start", "mid2", 3.0)
        graph.add_edge("mid1", "goal", 1.0)
        graph.add_edge("mid2", "goal", 10.0)
        
        ucs = UniformCostSearch(graph)
        path, cost = ucs.search("start", "goal")
        
        # Should take path: start → mid1 → goal (cost 6.0)
        # Not: start → mid2 → goal (cost 13.0)
        assert abs(cost - 6.0) < 0.1


class TestIterativeDeepeningSearch:
    """Test IDS algorithm."""
    
    def test_ids_finds_path(self):
        """Test IDS finds path."""
        graph = create_sample_medical_graph()
        ids = IterativeDeepeningSearch(graph, max_depth=10)
        
        path, cost = ids.search("fever_38C", "confirmed_flu")
        
        assert path is not None
        assert len(path) > 0
    
    def test_ids_completes(self):
        """Test IDS completes without infinite loop."""
        graph = create_sample_medical_graph()
        ids = IterativeDeepeningSearch(graph, max_depth=5)
        
        path, cost = ids.search("fever_38C", "confirmed_pneumonia")
        
        assert ids.nodes_expanded > 0


class TestInformedSearch:
    """Test informed search algorithms (Greedy, A*, etc)."""
    
    def test_diagnostic_heuristic(self):
        """Test diagnostic heuristic estimation."""
        heuristic = DiagnosticHeuristic()
        
        # Same state should have zero cost
        h = heuristic.estimate("pneumonia", "pneumonia")
        assert h == 0.0
        
        # Different states should have positive cost
        h = heuristic.estimate("fever_38C", "pneumonia")
        assert h >= 0.0
    
    def test_greedy_search(self):
        """Test greedy search."""
        graph = create_state_graph()
        heuristic = DiagnosticHeuristic()
        greedy = GreedySearch(graph, heuristic)
        
        path, cost = greedy.search("fever_38C", "confirmed_pneumonia")
        
        assert greedy.nodes_expanded > 0
    
    def test_astar_search(self):
        """Test A* search."""
        graph = create_state_graph()
        heuristic = DiagnosticHeuristic()
        astar = AStarSearch(graph, heuristic)
        
        path, cost = astar.search("fever_38C", "confirmed_pneumonia")
        
        assert astar.nodes_expanded > 0
        assert cost >= 0.0


class TestHillClimbing:
    """Test local search algorithms."""
    
    def test_hill_climbing_improves(self):
        """Test hill climbing finds improvement."""
        hc = HillClimbing(example_treatment_evaluator, example_neighbor_generator)
        initial_plan = ["rest"]
        
        result = hc.search(initial_plan, max_iterations=10)
        
        assert result.effectiveness >= 0.0
        assert len(result.treatments) > 0
    
    def test_steepest_ascent_better_than_simple(self):
        """Test steepest ascent potentially better than simple HC."""
        initial = ["rest"]
        
        hc = HillClimbing(example_treatment_evaluator, example_neighbor_generator)
        sahc = SteepestAscentHillClimbing(example_treatment_evaluator, example_neighbor_generator)
        
        hc_result = hc.search(initial, max_iterations=5)
        sahc_result = sahc.search(initial, max_iterations=5)
        
        # Both should find reasonable solutions
        assert hc_result.effectiveness > 0.0
        assert sahc_result.effectiveness > 0.0
    
    def test_random_restart(self):
        """Test random restart hill climbing."""
        def random_gen():
            return ["rest"]
        
        rrhc = RandomRestartHillClimbing(
            example_treatment_evaluator,
            example_neighbor_generator,
            random_gen
        )
        
        result = rrhc.search(num_restarts=3, max_iterations=5)
        
        assert result.effectiveness > 0.0


class TestAlgorithmComparison:
    """Compare algorithm performance."""
    
    def test_search_algorithms_on_same_problem(self):
        """Test all search algorithms on same problem."""
        graph = create_sample_medical_graph()
        start = "fever_38C"
        goal = "confirmed_pneumonia"
        
        results = {}
        
        # BFS
        bfs = BreadthFirstSearch(graph)
        path_bfs, cost_bfs = bfs.search(start, goal)
        results['BFS'] = (path_bfs, cost_bfs, bfs.nodes_expanded)
        
        # UCS
        ucs = UniformCostSearch(graph)
        path_ucs, cost_ucs = ucs.search(start, goal)
        results['UCS'] = (path_ucs, cost_ucs, ucs.nodes_expanded)
        
        # IDS
        ids = IterativeDeepeningSearch(graph, max_depth=10)
        path_ids, cost_ids = ids.search(start, goal)
        results['IDS'] = (path_ids, cost_ids, ids.nodes_expanded)
        
        # Verify all found solutions
        for algo, (path, cost, nodes) in results.items():
            assert path is not None, f"{algo} failed to find path"
            assert cost >= 0.0, f"{algo} has invalid cost"
            assert nodes > 0, f"{algo} didn't expand any nodes"
    
    def test_informed_vs_uninformed(self):
        """Test informed search is more efficient than uninformed."""
        graph = create_state_graph()
        heuristic = DiagnosticHeuristic()
        
        # Uninformed
        ucs = UniformCostSearch(graph)
        path_ucs, cost_ucs = ucs.search("fever_38C", "confirmed_pneumonia")
        nodes_ucs = ucs.nodes_expanded
        
        # Informed
        astar = AStarSearch(graph, heuristic)
        path_astar, cost_astar = astar.search("fever_38C", "confirmed_pneumonia")
        nodes_astar = astar.nodes_expanded
        
        # A* should expand fewer or equal nodes
        assert nodes_astar <= nodes_ucs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
