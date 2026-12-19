"""
Expecti-Minimax Algorithm for Medical Decision Making under Uncertainty
Handles probabilistic patient responses and uncertain test outcomes.
"""

from typing import Dict, List, Tuple, Optional
from enum import Enum


class ProbabilityModel:
    """Models probability distributions for uncertain medical outcomes."""
    
    # Test outcome probabilities (likelihood of positive/negative)
    test_probabilities = {
        "blood_test": {"positive": 0.6, "negative": 0.4},
        "chest_xray": {"positive": 0.7, "negative": 0.3},
        "throat_culture": {"positive": 0.5, "negative": 0.5},
        "ct_scan": {"positive": 0.8, "negative": 0.2},
    }
    
    # Disease progression probabilities given patient state
    disease_progression = {
        "stable": {"stable": 0.7, "mild": 0.2, "moderate": 0.1},
        "mild": {"stable": 0.3, "mild": 0.4, "moderate": 0.3},
        "moderate": {"mild": 0.1, "moderate": 0.4, "severe": 0.5},
    }
    
    # Patient response to treatment probabilities
    treatment_response = {
        "antibiotics": {"positive": 0.75, "neutral": 0.20, "negative": 0.05},
        "rest": {"positive": 0.60, "neutral": 0.35, "negative": 0.05},
        "fluids": {"positive": 0.65, "neutral": 0.30, "negative": 0.05},
    }
    
    @staticmethod
    def get_test_outcomes(test: str) -> Dict[str, float]:
        """Get probability distribution for test outcomes."""
        return ProbabilityModel.test_probabilities.get(test, {"positive": 0.5, "negative": 0.5})
    
    @staticmethod
    def get_disease_progression(current_state: str) -> Dict[str, float]:
        """Get probability distribution for disease progression."""
        return ProbabilityModel.disease_progression.get(current_state, {"stable": 0.5})
    
    @staticmethod
    def get_treatment_response(treatment: str) -> Dict[str, float]:
        """Get probability distribution for treatment response."""
        return ProbabilityModel.treatment_response.get(treatment, {"neutral": 1.0})


class ProbabilisticGameNode:
    """Node in expecti-minimax tree with probabilities."""
    
    def __init__(self, state: str, is_max: bool, depth: int):
        """
        Initialize node.
        
        Args:
            state: Current game state
            is_max: True if maximizing player
            depth: Depth in tree
        """
        self.state = state
        self.is_max = is_max
        self.depth = depth
        self.children = []
        self.probabilities = {}
        self.value = None


class ExpectiMinimax:
    """
    Expecti-Minimax Algorithm.
    
    Extends minimax to handle probability nodes (chance nodes).
    Three types of nodes:
    - Max nodes (Clinician chooses)
    - Min nodes (Disease/Nature selects)
    - Chance nodes (Uncertain outcomes)
    
    Characteristics:
    - Optimal for stochastic games
    - Considers probability distributions
    - Chooses action with highest expected value
    """
    
    def __init__(self, max_depth: int = 4):
        """
        Initialize Expecti-Minimax.
        
        Args:
            max_depth: Maximum search depth
        """
        self.max_depth = max_depth
        self.nodes_evaluated = 0
        self.chance_nodes = 0
    
    def evaluate_state(self, state: str) -> float:
        """
        Evaluate terminal state utility.
        
        Args:
            state: Terminal game state
        
        Returns:
            Utility value
        """
        # Simple evaluation based on state description
        utility = 50.0
        
        if "confirmed" in state:
            utility += 30.0
        if "recovered" in state:
            utility += 50.0
        if "critical" in state:
            utility -= 100.0
        if "stable" in state:
            utility += 20.0
        
        return utility
    
    def get_chance_outcomes(self, state: str, action: str) -> Dict[str, float]:
        """
        Get possible outcomes and probabilities for an action.
        
        Args:
            state: Current state
            action: Action being taken (test or treatment)
        
        Returns:
            Dictionary of {outcome: probability}
        """
        # For testing actions
        if "test" in action:
            return {"positive": 0.6, "negative": 0.4}
        
        # For treatment actions
        if "treat" in action:
            return {"effective": 0.7, "neutral": 0.2, "harmful": 0.1}
        
        # Default
        return {"continue": 1.0}
    
    def expectiminimax(self, state: str, depth: int, is_max: bool) -> Tuple[float, Optional[str]]:
        """
        Expecti-Minimax recursive search.
        
        Args:
            state: Current state
            depth: Current depth
            is_max: True if maximizing player
        
        Returns:
            Tuple of (expected_value, best_action)
        """
        self.nodes_evaluated += 1
        
        # Terminal condition
        if depth == 0:
            return self.evaluate_state(state), None
        
        # Get possible moves
        if is_max:
            # Maximizing player (Clinician) - chooses action
            actions = ["test_blood", "test_xray", "treat_antibiotics", "treat_rest"]
            
            if not actions:
                return self.evaluate_state(state), None
            
            max_value = float('-inf')
            best_action = None
            
            for action in actions:
                # For each action, consider chance outcomes
                outcomes = self.get_chance_outcomes(state, action)
                action_value = 0.0
                
                for outcome, probability in outcomes.items():
                    # New state after action and outcome
                    new_state = f"{state}_{action}_{outcome}"
                    
                    # Recurse with minimizing player (disease/nature)
                    value, _ = self.expectiminimax(new_state, depth - 1, False)
                    
                    # Add expected value
                    action_value += probability * value
                
                if action_value > max_value:
                    max_value = action_value
                    best_action = action
            
            return max_value, best_action
        
        else:
            # Minimizing player (Disease/Nature) - chooses progression
            progressions = ["stable", "mild_progression", "moderate_progression"]
            
            if not progressions:
                return self.evaluate_state(state), None
            
            min_value = float('inf')
            best_progression = None
            
            for progression in progressions:
                # Probability of each disease progression
                progression_probs = {
                    "stable": 0.4,
                    "mild_progression": 0.4,
                    "moderate_progression": 0.2
                }
                
                new_state = f"{state}_{progression}"
                value, _ = self.expectiminimax(new_state, depth - 1, True)
                
                expected_value = progression_probs.get(progression, 0.33) * value
                
                if expected_value < min_value:
                    min_value = expected_value
                    best_progression = progression
            
            return min_value, best_progression
    
    def get_best_action(self, state: str) -> Tuple[str, float]:
        """
        Get best action considering uncertainty.
        
        Args:
            state: Current game state
        
        Returns:
            Tuple of (best_action, expected_utility)
        """
        self.nodes_evaluated = 0
        self.chance_nodes = 0
        value, action = self.expectiminimax(state, self.max_depth, is_max=True)
        return action, value


class MonteCarloExpectiMinimax:
    """
    Monte Carlo Expecti-Minimax (sampling-based approach).
    
    Instead of evaluating all possible outcomes, samples from probability distributions.
    
    Characteristics:
    - Faster than full expecti-minimax for large branching factors
    - Approximate but efficient
    - Useful for real-time decision making
    """
    
    def __init__(self, max_depth: int = 4, num_samples: int = 10):
        """
        Initialize Monte Carlo Expecti-Minimax.
        
        Args:
            max_depth: Maximum search depth
            num_samples: Number of samples per chance node
        """
        self.max_depth = max_depth
        self.num_samples = num_samples
        self.simulations = 0
    
    def simulate(self, state: str, depth: int, is_max: bool) -> float:
        """
        Simulate one random playout.
        
        Args:
            state: Current state
            depth: Current depth
            is_max: True if max player
        
        Returns:
            Terminal utility value
        """
        self.simulations += 1
        
        if depth == 0:
            return self._evaluate(state)
        
        # Random action
        if is_max:
            actions = ["test_blood", "test_xray", "treat_antibiotics"]
        else:
            actions = ["stable", "mild", "moderate"]
        
        import random
        action = random.choice(actions)
        
        # Recurse
        return self.simulate(f"{state}_{action}", depth - 1, not is_max)
    
    def _evaluate(self, state: str) -> float:
        """Simple state evaluation."""
        utility = 50.0
        if "test" in state:
            utility += 10.0
        if "treat" in state:
            utility += 15.0
        return utility
    
    def get_best_action(self, state: str) -> Tuple[str, float]:
        """Get best action via Monte Carlo sampling."""
        actions = ["test_blood", "test_xray", "treat_antibiotics", "treat_rest"]
        
        best_action = None
        best_value = float('-inf')
        
        for action in actions:
            # Run simulations for this action
            total_utility = 0.0
            
            for _ in range(self.num_samples):
                new_state = f"{state}_{action}"
                utility = self.simulate(new_state, self.max_depth - 1, False)
                total_utility += utility
            
            avg_utility = total_utility / self.num_samples
            
            if avg_utility > best_value:
                best_value = avg_utility
                best_action = action
        
        return best_action, best_value


if __name__ == "__main__":
    print("=" * 60)
    print("EXPECTI-MINIMAX - PROBABILISTIC MEDICAL DECISIONS")
    print("=" * 60)
    
    initial_state = "fever_cough_fatigue"
    
    # Expecti-Minimax
    print("\nExpecti-Minimax (depth=3):")
    em = ExpectiMinimax(max_depth=3)
    best_action, expected_utility = em.get_best_action(initial_state)
    print(f"  Best Action: {best_action}")
    print(f"  Expected Utility: {expected_utility:.2f}")
    print(f"  Nodes Evaluated: {em.nodes_evaluated}")
    
    # Monte Carlo Expecti-Minimax
    print("\nMonte Carlo Expecti-Minimax (depth=3, samples=5):")
    mcem = MonteCarloExpectiMinimax(max_depth=3, num_samples=5)
    best_action, expected_utility = mcem.get_best_action(initial_state)
    print(f"  Best Action: {best_action}")
    print(f"  Expected Utility: {expected_utility:.2f}")
    print(f"  Simulations Run: {mcem.simulations}")
