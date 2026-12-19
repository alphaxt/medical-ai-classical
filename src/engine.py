"""
Medical Diagnosis Engine
Unified orchestrator integrating all search, optimization, and logic algorithms
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from utils.validators import (
    calculate_bmi, classify_bmi, calculate_risk_score,
    validate_patient_metrics, classify_blood_pressure, classify_fever
)
from utils.parsers import SymptomParser, LabResultParser
from search.uninformed import BreadthFirstSearch, DepthLimitedSearch, UniformCostSearch, IterativeDeepeningSearch, MedicalStateGraph
from search.informed import AStarSearch, DiagnosticHeuristic, GreedySearch
from search.local_search import HillClimbing
from adversarial.minimax import Minimax, AlphaBetaMinimax, MedicalGameState
from logic.propositional import PropositionalLogic, Sentence, Proposition, Connective


class SearchStrategy(Enum):
    """Available search strategies."""
    BFS = "bfs"
    DLS = "dls"
    UCS = "ucs"
    IDS = "ids"
    GREEDY = "greedy"
    ASTAR = "astar"
    HILL_CLIMBING = "hill_climbing"


@dataclass
class PatientProfile:
    """Complete patient profile for diagnosis."""
    id: str
    name: str
    age: int
    gender: str
    weight_kg: float
    height_m: float
    systolic_bp: int
    diastolic_bp: int
    temp_c: float
    cholesterol: int
    symptoms: List[str]
    medical_history: List[str]
    allergies: List[str]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'name': self.name,
            'age': self.age,
            'gender': self.gender,
            'weight_kg': self.weight_kg,
            'height_m': self.height_m,
            'systolic_bp': self.systolic_bp,
            'diastolic_bp': self.diastolic_bp,
            'temp_c': self.temp_c,
            'cholesterol': self.cholesterol,
            'symptoms': self.symptoms,
            'medical_history': self.medical_history,
            'allergies': self.allergies,
        }


@dataclass
class DiagnosisResult:
    """Result of diagnostic search."""
    patient_id: str
    diagnosis: str
    confidence: float
    path: List[str]
    cost: float
    nodes_expanded: int
    algorithm: str
    reasoning: str


class DiagnosticEngine:
    """
    Central diagnostic engine integrating all AI algorithms.
    
    Workflow:
    1. Validate patient data
    2. Calculate clinical metrics (BMI, risk score, vitals)
    3. Build medical state graph
    4. Apply search algorithm
    5. Verify with logic inference
    6. Generate clinical report
    """
    
    def __init__(self):
        """Initialize diagnostic engine."""
        self.medical_graph = self._build_medical_graph()
        self.heuristic = DiagnosticHeuristic()
        self.patients: Dict[str, PatientProfile] = {}
        self.diagnoses: Dict[str, DiagnosisResult] = {}
    
    def _build_medical_graph(self) -> MedicalStateGraph:
        """
        Build comprehensive medical state graph.
        Maps symptoms → tests → diseases → confirmed diagnoses.
        """
        graph = MedicalStateGraph()
        
        # Symptom clusters to initial tests
        graph.add_edge("fever_cough_fatigue", "chest_xray", 2.0)
        graph.add_edge("fever_cough_fatigue", "throat_culture", 1.5)
        graph.add_edge("fever_cough_fatigue", "blood_test", 2.5)
        
        graph.add_edge("chest_pain", "ekg", 1.0)
        graph.add_edge("chest_pain", "chest_xray", 2.0)
        graph.add_edge("chest_pain", "troponin_test", 1.5)
        
        graph.add_edge("shortness_breath", "chest_xray", 2.0)
        graph.add_edge("shortness_breath", "pulse_ox", 0.5)
        graph.add_edge("shortness_breath", "ct_pulmonary", 3.0)
        
        # Test results to disease candidates
        graph.add_edge("chest_xray", "pneumonia", 1.0)
        graph.add_edge("chest_xray", "bronchitis", 0.8)
        graph.add_edge("chest_xray", "tuberculosis", 1.5)
        
        graph.add_edge("throat_culture", "strep_throat", 0.5)
        graph.add_edge("throat_culture", "mononucleosis", 0.8)
        
        graph.add_edge("blood_test", "flu", 0.6)
        graph.add_edge("blood_test", "covid", 1.2)
        graph.add_edge("blood_test", "dengue", 1.0)
        
        graph.add_edge("ekg", "myocardial_infarction", 1.0)
        graph.add_edge("ekg", "arrhythmia", 0.8)
        
        graph.add_edge("troponin_test", "myocardial_infarction", 0.5)
        graph.add_edge("troponin_test", "unstable_angina", 0.7)
        
        # Disease confirmation
        graph.add_edge("pneumonia", "confirmed_pneumonia", 0.5)
        graph.add_edge("flu", "confirmed_flu", 0.3)
        graph.add_edge("covid", "confirmed_covid", 0.4)
        graph.add_edge("strep_throat", "confirmed_strep", 0.6)
        graph.add_edge("myocardial_infarction", "confirmed_mi", 0.5)
        
        return graph
    
    def register_patient(self, patient: PatientProfile) -> Tuple[bool, str]:
        """
        Register patient in system.
        
        Args:
            patient: PatientProfile
        
        Returns:
            Tuple of (success, message)
        """
        # Validate patient data
        is_valid, msg = validate_patient_metrics(patient.to_dict())
        if not is_valid:
            return False, f"Validation failed: {msg}"
        
        self.patients[patient.id] = patient
        return True, f"Patient {patient.name} registered successfully"
    
    def calculate_patient_metrics(self, patient: PatientProfile) -> Dict[str, float]:
        """Calculate clinical metrics for patient."""
        metrics = {}
        
        # Anthropometric
        metrics['bmi'] = calculate_bmi(patient.weight_kg, patient.height_m)
        metrics['bmi_class'] = classify_bmi(metrics['bmi'])
        
        # Cardiovascular
        metrics['risk_score'] = calculate_risk_score(
            patient.age,
            patient.systolic_bp,
            patient.diastolic_bp,
            patient.cholesterol
        )
        metrics['bp_class'] = classify_blood_pressure(patient.systolic_bp, patient.diastolic_bp)
        metrics['temp_class'] = classify_fever(patient.temp_c)
        
        return metrics
    
    def parse_symptoms(self, symptom_input: str) -> Tuple[List[str], List[str]]:
        """Parse symptom input."""
        recognized, unrecognized = SymptomParser.parse_symptom_input(symptom_input)
        return recognized, unrecognized
    
    def diagnose(self, patient_id: str, symptoms: List[str],
                strategy: SearchStrategy = SearchStrategy.ASTAR) -> DiagnosisResult:
        """
        Perform diagnosis using specified search strategy.
        
        Args:
            patient_id: Patient identifier
            symptoms: List of symptoms
            strategy: Search algorithm to use
        
        Returns:
            DiagnosisResult object
        """
        if patient_id not in self.patients:
            raise ValueError(f"Patient {patient_id} not found")
        
        patient = self.patients[patient_id]
        
        # Build initial state from symptoms
        initial_state = "_".join(symptoms)
        
        # Select and run search algorithm
        diagnosis_path = None
        cost = 0.0
        nodes_expanded = 0
        
        if strategy == SearchStrategy.BFS:
            search = BreadthFirstSearch(self.medical_graph)
            diagnosis_path, cost = search.search(initial_state, "confirmed_pneumonia")
            nodes_expanded = search.nodes_expanded
        
        elif strategy == SearchStrategy.UCS:
            search = UniformCostSearch(self.medical_graph)
            diagnosis_path, cost = search.search(initial_state, "confirmed_flu")
            nodes_expanded = search.nodes_expanded
        
        elif strategy == SearchStrategy.IDS:
            search = IterativeDeepeningSearch(self.medical_graph)
            diagnosis_path, cost = search.search(initial_state, "confirmed_covid")
            nodes_expanded = search.nodes_expanded
        
        elif strategy == SearchStrategy.GREEDY or strategy == SearchStrategy.ASTAR:
            # Convert graph for informed search
            graph_dict = self.medical_graph.graph
            
            if strategy == SearchStrategy.ASTAR:
                search = AStarSearch(graph_dict, self.heuristic)
            else:
                search = GreedySearch(graph_dict, self.heuristic)
            
            diagnosis_path, cost = search.search(initial_state, "confirmed_pneumonia")
            nodes_expanded = search.nodes_expanded
        
        # Determine final diagnosis
        final_diagnosis = diagnosis_path[-1] if diagnosis_path else "inconclusive"
        confidence = self._calculate_confidence(cost, nodes_expanded)
        
        # Create result
        result = DiagnosisResult(
            patient_id=patient_id,
            diagnosis=final_diagnosis,
            confidence=confidence,
            path=diagnosis_path or [],
            cost=cost,
            nodes_expanded=nodes_expanded,
            algorithm=strategy.value,
            reasoning=self._generate_reasoning(patient, symptoms, diagnosis_path)
        )
        
        self.diagnoses[patient_id] = result
        return result
    
    def adversarial_treatment_planning(self, patient_id: str) -> Dict:
        """
        Plan treatment using adversarial search (Minimax).
        Considers clinician vs. disease progression.
        
        Args:
            patient_id: Patient identifier
        
        Returns:
            Treatment plan dictionary
        """
        if patient_id not in self.patients:
            raise ValueError(f"Patient {patient_id} not found")
        
        patient = self.patients[patient_id]
        initial_state = MedicalGameState(f"{patient.name}_fever_{patient.temp_c}C")
        
        # Use Alpha-Beta for efficiency
        ab = AlphaBetaMinimax(max_depth=3)
        best_move, utility = ab.get_best_move(initial_state)
        
        return {
            'recommended_action': best_move,
            'expected_utility': utility,
            'nodes_evaluated': ab.nodes_evaluated,
            'nodes_pruned': ab.nodes_pruned,
        }
    
    def optimize_lab_routing(self, patient_id: str, labs: List[str]) -> Dict:
        """
        Optimize lab visit routing for patient using genetic algorithm.
        
        Args:
            patient_id: Patient identifier
            labs: List of labs to visit
        
        Returns:
            Optimal route dictionary
        """
        # Import here to avoid circular dependency
        from genetic.ga_tsp import Location, create_distance_matrix, GeneticAlgorithm
        
        # Create location objects
        locations = [Location(lab, i * 5, i * 3) for i, lab in enumerate(labs)]
        distance_matrix = create_distance_matrix(locations)
        
        # Run GA
        ga = GeneticAlgorithm(
            num_locations=len(locations),
            distance_matrix=distance_matrix,
            population_size=30,
            generations=100
        )
        
        best_route, fitness_history = ga.run()
        
        return {
            'optimal_order': [labs[i] for i in best_route.locations],
            'total_distance': best_route.total_distance,
            'route_efficiency': best_route.fitness,
        }
    
    def verify_diagnosis_logic(self, patient_id: str, diagnosis: str) -> Dict:
        """
        Verify diagnosis using propositional logic inference.
        
        Args:
            patient_id: Patient identifier
            diagnosis: Proposed diagnosis
        
        Returns:
            Verification result dictionary
        """
        if patient_id not in self.patients:
            raise ValueError(f"Patient {patient_id} not found")
        
        patient = self.patients[patient_id]
        
        # Build logical KB from patient data
        kb = []
        
        # Symptoms as facts
        for symptom in patient.symptoms:
            kb.append(Sentence(Proposition(symptom), None, None))
        
        # Simple rules
        if "fever" in patient.symptoms and "cough" in patient.symptoms:
            # fever AND cough → pneumonia
            fever = Proposition("fever")
            cough = Proposition("cough")
            pneumonia = Proposition("pneumonia")
            
            rule = Sentence(
                Sentence(fever, Connective.AND, cough),
                Connective.IMPLIES,
                pneumonia
            )
            kb.append(rule)
        
        # Check if diagnosis is entailed
        diagnosis_prop = Proposition(diagnosis.replace("confirmed_", ""))
        diagnosis_sentence = Sentence(diagnosis_prop, None, None)
        
        entails = PropositionalLogic.entails(kb, diagnosis_sentence)
        
        return {
            'diagnosis': diagnosis,
            'logically_consistent': entails,
            'kb_size': len(kb),
            'confidence_boost': 0.2 if entails else -0.1,
        }
    
    def _calculate_confidence(self, cost: float, nodes_expanded: int) -> float:
        """Calculate diagnostic confidence score."""
        # Inverse relationship with cost
        cost_factor = max(0.3, 1.0 - (cost / 10.0))
        
        # Inverse relationship with nodes expanded (more search = less certain)
        nodes_factor = max(0.3, 1.0 - (nodes_expanded / 100.0))
        
        # Combined confidence (0-1)
        confidence = (cost_factor * 0.6 + nodes_factor * 0.4)
        return min(1.0, max(0.0, confidence))
    
    def _generate_reasoning(self, patient: PatientProfile, 
                           symptoms: List[str], path: Optional[List[str]]) -> str:
        """Generate human-readable reasoning."""
        if not path:
            return "Diagnostic search inconclusive"
        
        reasoning = f"Patient {patient.name} ({patient.age}y/o) presented with: {', '.join(symptoms)}. "
        reasoning += f"Diagnostic pathway: {' → '.join(path[:3])}... "
        reasoning += f"Final diagnosis: {path[-1]} (confidence: moderate)"
        
        return reasoning
    
    def generate_clinical_report(self, patient_id: str) -> str:
        """Generate comprehensive clinical report."""
        if patient_id not in self.patients:
            return "Patient not found"
        
        patient = self.patients[patient_id]
        diagnosis = self.diagnoses.get(patient_id)
        metrics = self.calculate_patient_metrics(patient)
        
        report = f"""
╔════════════════════════════════════════════════════════════╗
║           CLINICAL DIAGNOSTIC REPORT                       ║
╚════════════════════════════════════════════════════════════╝

PATIENT INFORMATION:
  ID: {patient.id}
  Name: {patient.name}
  Age: {patient.age} years
  Gender: {patient.gender}

VITALS & MEASUREMENTS:
  BMI: {metrics['bmi']:.2f} ({metrics['bmi_class']})
  BP: {patient.systolic_bp}/{patient.diastolic_bp} mmHg ({metrics['bp_class']})
  Temperature: {patient.temp_c}°C ({metrics['temp_class']})
  Cardiovascular Risk: {metrics['risk_score']:.1f}/100

PRESENTING SYMPTOMS:
  {', '.join(patient.symptoms)}

DIAGNOSTIC FINDINGS:
  Algorithm: {diagnosis.algorithm if diagnosis else 'N/A'}
  Diagnosis: {diagnosis.diagnosis if diagnosis else 'Pending'}
  Confidence: {diagnosis.confidence * 100:.1f}% if diagnosis else 'N/A'
  
DIAGNOSTIC PATH:
  {' → '.join(diagnosis.path) if diagnosis and diagnosis.path else 'No path found'}

CLINICAL REASONING:
  {diagnosis.reasoning if diagnosis else 'Diagnosis pending'}

═══════════════════════════════════════════════════════════════
Report generated by Medical Diagnosis AI Engine
        """
        
        return report


if __name__ == "__main__":
    print("=" * 60)
    print("MEDICAL DIAGNOSIS ENGINE - DEMONSTRATION")
    print("=" * 60)
    
    # Initialize engine
    engine = DiagnosticEngine()
    
    # Create patient
    patient = PatientProfile(
        id="P001",
        name="John Doe",
        age=55,
        gender="Male",
        weight_kg=85.0,
        height_m=1.80,
        systolic_bp=140,
        diastolic_bp=90,
        temp_c=38.5,
        cholesterol=245,
        symptoms=["fever", "cough", "fatigue"],
        medical_history=["hypertension"],
        allergies=["penicillin"]
    )
    
    # Register patient
    success, msg = engine.register_patient(patient)
    print(f"\nPatient Registration: {msg}")
    
    # Calculate metrics
    print("\nPatient Metrics:")
    metrics = engine.calculate_patient_metrics(patient)
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    # Perform diagnosis
    print("\n" + "=" * 60)
    print("Running Diagnosis with A* Search")
    print("=" * 60)
    
    diagnosis = engine.diagnose("P001", ["fever_cough_fatigue"], SearchStrategy.ASTAR)
    print(f"\nDiagnosis Result:")
    print(f"  Diagnosis: {diagnosis.diagnosis}")
    print(f"  Confidence: {diagnosis.confidence * 100:.1f}%")
    print(f"  Cost: {diagnosis.cost:.2f}")
    print(f"  Nodes Expanded: {diagnosis.nodes_expanded}")
    print(f"  Algorithm: {diagnosis.algorithm}")
    
    # Generate report
    print("\n" + engine.generate_clinical_report("P001"))
