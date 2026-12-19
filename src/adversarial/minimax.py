"""
Minimax Algorithm for Medical Adversarial Search
Implements: Minimax with game trees for clinical decision support
Used for treatment vs. disease progression scenarios (two-player game)
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from copy import deepcopy


@dataclass
class GameNode:
    """Represents a node in the medical game tree."""
    state: str  # Current patient state
    is_max_player: bool  # True if clinician (maximizer), False if disease (minimizer)
    depth: int  # Depth in tree
    utilities: List[float]  # Child utilities
    action: Optional[str] = None  # Action leading to this node
    value: Optional[float] = None  # Minimax value


class MedicalGameState:
    """
    Represents a game state in clinician vs. disease scenario.
    
    Max Player (Clinician): Chooses tests/treatments to maximize recovery
    Min Player (Disease): Nature selects disease progression to minimize recovery
    """
    
    def __init__(self, patient_condition: str):
        """
        Initialize game state.
        
        Args:
            patient_condition: Current patient condition description
        """
        self.patient_condition = patient_condition
        self.tests_ordered = []
        self.treatments_applied = []
        self.disease_progression = []
    
    def copy(self):
        """Create deep copy of game state."""
        new_state = MedicalGameState(self.patient_condition)
        new_state.tests_ordered = self.tests_ordered.copy()
        new_state.treatments_applied = self.treatments_applied.copy()
        new_state.disease_progression = self.disease_progression.copy()
        return new_state
    
    def get_legal_moves(self, is_max: bool) -> List[str]:
        """
        Get legal moves for current player.
        
        Args:
            is_max: True if clinician, False if disease
        
        Returns:
            List of possible actions
        """
        if is_max:
            # Clinician's actions: available tests
            available_tests = [
                "blood_test", "chest_xray", "throat_culture", 
                "ct_scan", "ultrasound"
            ]
            return [t for t in available_tests if t not in self.tests_ordered]
        else:
            # Disease's actions: possible progressions
            progressions = [
                "stable", "mild_progression", "moderate_progression", 
                "severe_progression", "critical"
            ]
            return progressions
    
    def apply_move(self, move: str, is_max: bool) -> 'MedicalGameState':
        """
        Apply a move and return new state.
        
        Args:
            move: Action to apply
            is_max: True if clinician move, False if disease move
        
        Returns:
            New game state
        """
        new_state = self.copy()
        
        if is_max:
            new_state.tests_ordered.append(move)
        else:
            new_state.disease_progression.append(move)
        
        return new_state
    
    def is_terminal(self) -> bool:
        """Check if game is over."""
        # Terminal if sufficient tests done or disease too advanced
        return len(self.tests_ordered) >= 3 or "critical" in self.disease_progression
    
    def __str__(self):
        return f"State(tests={len(self.tests_ordered)}, progressions={len(self.disease_progression)})"


class MinimaxEvaluator:
    """Evaluates terminal game states."""
    
    @staticmethod
    def evaluate(state: MedicalGameState) -> float:
        """
        Evaluate terminal state - utility score for clinician.
        
        Higher score = better patient outcome
        
        Args:
            state: Terminal game state
        
        Returns:
            Utility value (typically -100 to +100)
        """
        # Base score
        utility = 50.0
        
        # Reward for tests (more information)
        utility += len(state.tests_ordered) * 10.0
        
        # Penalty for disease progression
        if "mild_progression" in state.disease_progression:
            utility -= 15.0
        if "moderate_progression" in state.disease_progression:
            utility -= 30.0
        if "severe_progression" in state.disease_progression:
            utility -= 50.0
        if "critical" in state.disease_progression:
            utility -= 100.0
        
        # Reward for stability
        if "stable" in state.disease_progression:
            utility += 20.0
        
        return utility


class Minimax:
    """
    Minimax Algorithm for Medical Decision Making.
    
    Characteristics:
    - Complete (explores entire tree)
    - Optimal (finds best move assuming optimal opponent)
    - Exponential time complexity
    - Assumes perfect information and rational players
    """
    
    def __init__(self, max_depth: int = 4):
        """
        Initialize Minimax.
        
        Args:
            max_depth: Maximum depth to search
        """
        self.max_depth = max_depth
        self.nodes_evaluated = 0
    
    def minimax(self, state: MedicalGameState, depth: int, is_max: bool) -> Tuple[float, Optional[str]]:
        """
        Minimax recursive search.
        
        Args:
            state: Current game state
            depth: Current depth
            is_max: True if maximizing player (clinician)
        
        Returns:
            Tuple of (best_value, best_move)
        """
        self.nodes_evaluated += 1
        
        # Terminal node
        if depth == 0 or state.is_terminal():
            value = MinimaxEvaluator.evaluate(state)
            return value, None
        
        legal_moves = state.get_legal_moves(is_max)
        
        if not legal_moves:
            value = MinimaxEvaluator.evaluate(state)
            return value, None
        
        if is_max:
            # Maximizing player (Clinician)
            max_value = float('-inf')
            best_move = None
            
            for move in legal_moves:
                new_state = state.apply_move(move, is_max=True)
                value, _ = self.minimax(new_state, depth - 1, False)
                
                if value > max_value:
                    max_value = value
                    best_move = move
            
            return max_value, best_move
        
        else:
            # Minimizing player (Disease/Nature)
            min_value = float('inf')
            best_move = None
            
            for move in legal_moves:
                new_state = state.apply_move(move, is_max=False)
                value, _ = self.minimax(new_state, depth - 1, True)
                
                if value < min_value:
                    min_value = value
                    best_move = move
            
            return min_value, best_move
    
    def get_best_move(self, state: MedicalGameState) -> Tuple[str, float]:
        """
        Get best move for clinician (maximizing player).
        
        Args:
            state: Current game state
        
        Returns:
            Tuple of (best_action, expected_utility)
        """
        self.nodes_evaluated = 0
        value, move = self.minimax(state, self.max_depth, is_max=True)
        return move, value


class AlphaBetaMinimax:
    """
    Alpha-Beta Pruning enhancement to Minimax.
    
    Characteristics:
    - Same optimal move as Minimax
    - Prunes branches that won't affect final decision
    - Typically 60-80% fewer nodes evaluated
    - Best case: O(b^(d/2)) instead of O(b^d)
    """
    
    def __init__(self, max_depth: int = 4):
        """
        Initialize Alpha-Beta Minimax.
        
        Args:
            max_depth: Maximum depth to search
        """
        self.max_depth = max_depth
        self.nodes_evaluated = 0
        self.nodes_pruned = 0
    
    def alpha_beta(self, state: MedicalGameState, depth: int, is_max: bool,
                   alpha: float, beta: float) -> Tuple[float, Optional[str]]:
        """
        Alpha-Beta pruning minimax.
        
        Args:
            state: Current game state
            depth: Current depth
            is_max: True if maximizing player
            alpha: Best value for maximizer so far
            beta: Best value for minimizer so far
        
        Returns:
            Tuple of (best_value, best_move)
        """
        self.nodes_evaluated += 1
        
        # Terminal node
        if depth == 0 or state.is_terminal():
            return MinimaxEvaluator.evaluate(state), None
        
        legal_moves = state.get_legal_moves(is_max)
        
        if not legal_moves:
            return MinimaxEvaluator.evaluate(state), None
        
        if is_max:
            # Maximizing player
            max_value = float('-inf')
            best_move = None
            
            for move in legal_moves:
                new_state = state.apply_move(move, is_max=True)
                value, _ = self.alpha_beta(new_state, depth - 1, False, alpha, beta)
                
                if value > max_value:
                    max_value = value
                    best_move = move
                
                alpha = max(alpha, value)
                
                # Beta cutoff
                if alpha >= beta:
                    self.nodes_pruned += len(legal_moves) - legal_moves.index(move) - 1
                    break
            
            return max_value, best_move
        
        else:
            # Minimizing player
            min_value = float('inf')
            best_move = None
            
            for move in legal_moves:
                new_state = state.apply_move(move, is_max=False)
                value, _ = self.alpha_beta(new_state, depth - 1, True, alpha, beta)
                
                if value < min_value:
                    min_value = value
                    best_move = move
                
                beta = min(beta, value)
                
                # Alpha cutoff
                if alpha >= beta:
                    self.nodes_pruned += len(legal_moves) - legal_moves.index(move) - 1
                    break
            
            return min_value, best_move
    
    def get_best_move(self, state: MedicalGameState) -> Tuple[str, float]:
        """Get best move with alpha-beta pruning."""
        self.nodes_evaluated = 0
        self.nodes_pruned = 0
        value, move = self.alpha_beta(state, self.max_depth, is_max=True,
                                      alpha=float('-inf'), beta=float('inf'))
        return move, value


if __name__ == "__main__":
    print("=" * 60)
    print("MINIMAX & ALPHA-BETA PRUNING - CLINICAL DECISION SUPPORT")
    print("=" * 60)
    
    # Initial patient state
    initial_state = MedicalGameState("fever_38C_cough_fatigue")
    
    # Minimax
    print("\nMinimax Search (depth=3):")
    mm = Minimax(max_depth=3)
    best_move, utility = mm.get_best_move(initial_state)
    print(f"  Best Move (Clinician): {best_move}")
    print(f"  Expected Utility: {utility:.1f}")
    print(f"  Nodes Evaluated: {mm.nodes_evaluated}")
    
    # Alpha-Beta Pruning
    print("\nAlpha-Beta Minimax (depth=3):")
    ab = AlphaBetaMinimax(max_depth=3)
    best_move, utility = ab.get_best_move(initial_state)
    print(f"  Best Move (Clinician): {best_move}")
    print(f"  Expected Utility: {utility:.1f}")
    print(f"  Nodes Evaluated: {ab.nodes_evaluated}")
    print(f"  Nodes Pruned: {ab.nodes_pruned}")
    
    # Comparison
    efficiency = 100 * (1 - ab.nodes_evaluated / mm.nodes_evaluated)
    print(f"\n  Pruning Efficiency: {efficiency:.1f}%")
