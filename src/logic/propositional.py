"""
Propositional Logic for Medical Reasoning
Implements: Syntax, semantics, models, inference
"""

from enum import Enum
from typing import List, Dict, Set, Tuple, Optional
from itertools import product


class Connective(Enum):
    """Logical connectives."""
    NOT = "¬"
    AND = "∧"
    OR = "∨"
    IMPLIES = "→"
    IFF = "↔"


class Proposition:
    """Atomic proposition (variable)."""
    
    def __init__(self, name: str):
        """
        Initialize proposition.
        
        Args:
            name: Variable name (e.g., "has_fever", "has_pneumonia")
        """
        self.name = name
    
    def __str__(self):
        return self.name
    
    def __repr__(self):
        return self.name
    
    def __eq__(self, other):
        return isinstance(other, Proposition) and self.name == other.name
    
    def __hash__(self):
        return hash(self.name)


class Sentence:
    """Represents a logical sentence (formula)."""
    
    def __init__(self, left=None, connective=None, right=None):
        """
        Initialize sentence.
        
        Args:
            left: Left operand (Proposition or Sentence)
            connective: Logical connective (Connective enum)
            right: Right operand (Proposition or Sentence), or None for NOT
        """
        self.left = left
        self.connective = connective
        self.right = right
    
    def is_atomic(self) -> bool:
        """Check if sentence is atomic (single proposition)."""
        return isinstance(self.left, Proposition) and self.connective is None
    
    def __str__(self):
        if self.connective is None:
            return str(self.left)
        
        if self.connective == Connective.NOT:
            return f"¬{self.left}"
        
        return f"({self.left} {self.connective.value} {self.right})"
    
    def __repr__(self):
        return self.__str__()


class PropositionalLogic:
    """Propositional logic system for medical reasoning."""
    
    @staticmethod
    def parse_sentence(text: str) -> Sentence:
        """
        Parse textual representation into Sentence.
        Simple parser for basic sentences.
        
        Args:
            text: Textual representation (e.g., "fever AND pneumonia")
        
        Returns:
            Sentence object
        """
        # Simple tokenization
        text = text.strip()
        
        # Check for NOT
        if text.startswith("¬") or text.startswith("NOT "):
            prefix = "¬" if text.startswith("¬") else "NOT "
            inner_text = text[len(prefix):]
            inner = PropositionalLogic.parse_sentence(inner_text)
            return Sentence(inner, Connective.NOT, None)
        
        # Check for binary connectives
        for op, connective in [(" AND ", Connective.AND), 
                              (" OR ", Connective.OR),
                              (" → ", Connective.IMPLIES),
                              (" ↔ ", Connective.IFF)]:
            if op in text:
                parts = text.split(op, 1)
                left = PropositionalLogic.parse_sentence(parts[0].strip())
                right = PropositionalLogic.parse_sentence(parts[1].strip())
                return Sentence(left, connective, right)
        
        # Atomic proposition
        return Sentence(Proposition(text), None, None)
    
    @staticmethod
    def evaluate_sentence(sentence: Sentence, model: Dict[Proposition, bool]) -> bool:
        """
        Evaluate sentence under given model (truth assignment).
        
        Args:
            sentence: Sentence to evaluate
            model: Dictionary mapping propositions to truth values
        
        Returns:
            Truth value of sentence
        """
        if sentence.is_atomic():
            return model.get(sentence.left, False)
        
        if sentence.connective == Connective.NOT:
            return not PropositionalLogic.evaluate_sentence(sentence.left, model)
        
        left_val = PropositionalLogic.evaluate_sentence(sentence.left, model)
        right_val = PropositionalLogic.evaluate_sentence(sentence.right, model)
        
        if sentence.connective == Connective.AND:
            return left_val and right_val
        elif sentence.connective == Connective.OR:
            return left_val or right_val
        elif sentence.connective == Connective.IMPLIES:
            return (not left_val) or right_val
        elif sentence.connective == Connective.IFF:
            return left_val == right_val
        
        return False
    
    @staticmethod
    def get_propositions(sentence: Sentence) -> Set[Proposition]:
        """Extract all propositions from a sentence."""
        if sentence.is_atomic():
            return {sentence.left}
        
        props = set()
        if sentence.left:
            props.update(PropositionalLogic.get_propositions(sentence.left))
        if sentence.right:
            props.update(PropositionalLogic.get_propositions(sentence.right))
        
        return props
    
    @staticmethod
    def satisfiable(sentences: List[Sentence]) -> Tuple[bool, Optional[Dict[Proposition, bool]]]:
        """
        Check if set of sentences is satisfiable.
        
        Args:
            sentences: List of sentences
        
        Returns:
            Tuple of (is_satisfiable, satisfying_model)
        """
        # Collect all propositions
        all_props = set()
        for sentence in sentences:
            all_props.update(PropositionalLogic.get_propositions(sentence))
        
        all_props_list = list(all_props)
        
        # Try all possible models
        for truth_assignment in product([True, False], repeat=len(all_props_list)):
            model = dict(zip(all_props_list, truth_assignment))
            
            # Check if all sentences are true in this model
            if all(PropositionalLogic.evaluate_sentence(s, model) for s in sentences):
                return True, model
        
        return False, None
    
    @staticmethod
    def entails(kb: List[Sentence], query: Sentence) -> bool:
        """
        Check if knowledge base entails query.
        KB ⊨ α iff KB ∧ ¬α is unsatisfiable.
        
        Args:
            kb: Knowledge base (list of sentences)
            query: Query sentence
        
        Returns:
            True if KB entails query
        """
        # Create negation of query
        neg_query = Sentence(query, Connective.NOT, None)
        
        # Check if KB ∧ ¬query is unsatisfiable
        satisfiable, _ = PropositionalLogic.satisfiable(kb + [neg_query])
        
        return not satisfiable
    
    @staticmethod
    def generate_truth_table(sentence: Sentence) -> List[Tuple[Dict[Proposition, bool], bool]]:
        """
        Generate truth table for sentence.
        
        Args:
            sentence: Sentence to evaluate
        
        Returns:
            List of (model, truth_value) tuples
        """
        propositions = PropositionalLogic.get_propositions(sentence)
        props_list = sorted(list(propositions), key=lambda p: p.name)
        
        truth_table = []
        
        for assignment in product([True, False], repeat=len(props_list)):
            model = dict(zip(props_list, assignment))
            value = PropositionalLogic.evaluate_sentence(sentence, model)
            truth_table.append((model, value))
        
        return truth_table


class InferenceRules:
    """Standard inference rules for propositional logic."""
    
    @staticmethod
    def modus_ponens(implication: Sentence, premise: Sentence, 
                     model: Dict[Proposition, bool]) -> Optional[Proposition]:
        """
        Modus Ponens: From (P → Q) and P, infer Q.
        
        Args:
            implication: Sentence of form (P → Q)
            premise: Sentence P
            model: Current model
        
        Returns:
            Inferred proposition Q if applicable, else None
        """
        # Check if implication has correct form
        if implication.connective != Connective.IMPLIES:
            return None
        
        # Check if premise matches left side of implication
        if str(premise) == str(implication.left):
            if PropositionalLogic.evaluate_sentence(premise, model):
                # Infer right side
                if implication.right.is_atomic():
                    return implication.right.left
        
        return None
    
    @staticmethod
    def modus_tollens(implication: Sentence, neg_conclusion: Proposition,
                      model: Dict[Proposition, bool]) -> Optional[Proposition]:
        """
        Modus Tollens: From (P → Q) and ¬Q, infer ¬P.
        
        Args:
            implication: Sentence of form (P → Q)
            neg_conclusion: Negated conclusion (¬Q)
            model: Current model
        
        Returns:
            Negation of left side if applicable
        """
        if implication.connective != Connective.IMPLIES:
            return None
        
        # Check if negated conclusion matches right side
        if str(neg_conclusion) in str(implication.right):
            # Can infer ¬P
            if implication.left.is_atomic():
                return implication.left.left
        
        return None
    
    @staticmethod
    def and_elimination(conjunction: Sentence) -> List[Sentence]:
        """
        And-Elimination: From (P ∧ Q), infer P and Q.
        
        Args:
            conjunction: Sentence of form (P ∧ Q)
        
        Returns:
            List of inferred sentences
        """
        if conjunction.connective != Connective.AND:
            return []
        
        return [conjunction.left, conjunction.right]
    
    @staticmethod
    def or_introduction(sentence: Sentence) -> Sentence:
        """
        Or-Introduction: From P, infer (P ∨ Q) for any Q.
        
        Args:
            sentence: Premise P
        
        Returns:
            Sentence (P ∨ Q)
        """
        # Return (P ∨ P) for simplicity
        return Sentence(sentence, Connective.OR, sentence)


if __name__ == "__main__":
    print("=" * 60)
    print("PROPOSITIONAL LOGIC - MEDICAL REASONING")
    print("=" * 60)
    
    # Create propositions
    fever = Proposition("fever")
    pneumonia = Proposition("pneumonia")
    cough = Proposition("cough")
    
    # Simple KB: If fever AND cough, then pneumonia
    # fever ∧ cough → pneumonia
    premise = Sentence(
        Sentence(fever, Connective.AND, cough),
        Connective.IMPLIES,
        pneumonia
    )
    
    print(f"\nKnowledge Base:")
    print(f"  {premise}")
    
    # Test models
    model1 = {fever: True, cough: True, pneumonia: True}
    model2 = {fever: True, cough: True, pneumonia: False}
    
    print(f"\nModel 1 (fever=T, cough=T, pneumonia=T):")
    print(f"  Sentence value: {PropositionalLogic.evaluate_sentence(premise, model1)}")
    
    print(f"\nModel 2 (fever=T, cough=T, pneumonia=F):")
    print(f"  Sentence value: {PropositionalLogic.evaluate_sentence(premise, model2)}")
    
    # Entailment check
    print(f"\nEntailment Test:")
    kb = [premise]
    query = Sentence(pneumonia, None, None)
    
    # Can we infer pneumonia from (fever ∧ cough → pneumonia) and fever ∧ cough?
    observation = Sentence(fever, Connective.AND, cough)
    kb_with_observation = [premise, observation]
    
    entails = PropositionalLogic.entails(kb_with_observation, query)
    print(f"  Does KB entail pneumonia given (fever ∧ cough)? {entails}")
    
    # Truth table
    print(f"\nTruth Table for: (fever ∧ cough → pneumonia)")
    tt = PropositionalLogic.generate_truth_table(premise)
    print(f"  {'fever':<8} {'cough':<8} {'pneumonia':<12} {'Result':<8}")
    print(f"  " + "-" * 36)
    for model, value in tt:
        fever_val = model.get(fever, False)
        cough_val = model.get(cough, False)
        pneumonia_val = model.get(pneumonia, False)
        print(f"  {str(fever_val):<8} {str(cough_val):<8} {str(pneumonia_val):<12} {str(value):<8}")
