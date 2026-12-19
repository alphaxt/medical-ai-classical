"""
Interactive Demo Application for Medical Diagnosis AI System
Showcases all features and algorithms in action
"""

import sys
import os

# If running on Railway, don't execute demos
if os.environ.get('RAILWAY_ENVIRONMENT'):
    print("Running on Railway - demo disabled")
    sys.exit(0)

from typing import List
from engine import DiagnosticEngine, PatientProfile, SearchStrategy
from clinical_support import ClinicalDecisionSupport, RiskAssessment, RiskLevel
from search.uninformed import BreadthFirstSearch, UniformCostSearch, IterativeDeepeningSearch
from search.informed import AStarSearch, DiagnosticHeuristic
from adversarial.minimax import Minimax, AlphaBetaMinimax, MedicalGameState


class DemoApplication:
    """Interactive demo application."""
    
    def __init__(self):
        """Initialize demo."""
        self.engine = DiagnosticEngine()
        self.cdss = ClinicalDecisionSupport()
        self.patients = {}
    
    def print_header(self, title: str):
        """Print formatted header."""
        print("\n" + "=" * 70)
        print(f"  {title}")
        print("=" * 70)
    
    def print_section(self, title: str):
        """Print formatted section."""
        print(f"\n{title}")
        print("-" * len(title))
    
    def demo_patient_registration(self):
        """Demo: Patient registration and metrics."""
        self.print_header("DEMO 1: PATIENT REGISTRATION & METRICS")
        
        patients_data = [
            {
                'id': 'DEM001',
                'name': 'Alice Johnson',
                'age': 55,
                'gender': 'Female',
                'weight_kg': 72.0,
                'height_m': 1.65,
                'systolic_bp': 148,
                'diastolic_bp': 92,
                'temp_c': 38.8,
                'cholesterol': 280,
                'symptoms': ['fever', 'cough', 'chest pain'],
                'medical_history': ['hypertension', 'diabetes'],
                'allergies': ['penicillin', 'sulfonamides'],
            },
            {
                'id': 'DEM002',
                'name': 'Bob Smith',
                'age': 42,
                'gender': 'Male',
                'weight_kg': 95.0,
                'height_m': 1.80,
                'systolic_bp': 130,
                'diastolic_bp': 85,
                'temp_c': 37.2,
                'cholesterol': 220,
                'symptoms': ['sore throat', 'fever'],
                'medical_history': [],
                'allergies': [],
            },
        ]
        
        for patient_data in patients_data:
            patient = PatientProfile(**patient_data)
            success, msg = self.engine.register_patient(patient)
            
            print(f"\n• {patient.name} (ID: {patient.id})")
            print(f"  Status: {msg}")
            
            # Calculate metrics
            metrics = self.engine.calculate_patient_metrics(patient)
            print(f"  BMI: {metrics['bmi']:.2f} ({metrics['bmi_class']})")
            print(f"  Risk Score: {metrics['risk_score']:.1f}/100")
            print(f"  BP: {metrics['bp_class']}")
            print(f"  Temp: {metrics['temp_class']}")
    
    def demo_search_algorithms(self):
        """Demo: Compare search algorithms."""
        self.print_header("DEMO 2: SEARCH ALGORITHMS COMPARISON")
        
        patient_id = 'DEM001'
        symptoms = ["fever_cough_fatigue"]
        
        print(f"\nDiagnosing patient {patient_id} with symptoms: {symptoms}")
        
        algorithms = [
            (SearchStrategy.BFS, "Breadth-First Search"),
            (SearchStrategy.UCS, "Uniform Cost Search"),
            (SearchStrategy.IDS, "Iterative Deepening"),
            (SearchStrategy.ASTAR, "A* Search"),
        ]
        
        results = {}
        
        for strategy, name in algorithms:
            print(f"\n  Running {name}...")
            try:
                diagnosis = self.engine.diagnose(patient_id, symptoms, strategy)
                results[name] = diagnosis
                
                print(f"    ✓ Diagnosis: {diagnosis.diagnosis}")
                print(f"    ✓ Confidence: {diagnosis.confidence * 100:.1f}%")
                print(f"    ✓ Cost: {diagnosis.cost:.2f}")
                print(f"    ✓ Nodes Expanded: {diagnosis.nodes_expanded}")
                print(f"    ✓ Path Length: {len(diagnosis.path)}")
            except Exception as e:
                print(f"    ✗ Error: {str(e)}")
        
        # Compare efficiency
        self.print_section("Efficiency Comparison")
        print(f"{'Algorithm':<30} {'Nodes':<10} {'Cost':<10} {'Confidence':<12}")
        print("-" * 62)
        for name, diagnosis in results.items():
            print(f"{name:<30} {diagnosis.nodes_expanded:<10} {diagnosis.cost:<10.2f} {diagnosis.confidence*100:<11.1f}%")
    
    def demo_clinical_support(self):
        """Demo: Clinical decision support."""
        self.print_header("DEMO 3: CLINICAL DECISION SUPPORT")
        
        patient = self.engine.patients['DEM001']
        diagnosis = self.engine.diagnoses['DEM001']
        
        self.print_section("Risk Assessment")
        
        patient_data = patient.to_dict()
        metrics = self.engine.calculate_patient_metrics(patient)
        patient_data['cardio_risk_score'] = metrics['risk_score']
        
        risk_level = RiskAssessment.calculate_risk_level(patient_data)
        print(f"Risk Level: {risk_level.value.upper()}")
        
        monitoring = RiskAssessment.get_monitoring_frequency(risk_level)
        print(f"\nMonitoring Schedule:")
        for key, value in monitoring.items():
            print(f"  • {key}: {value}")
        
        self.print_section("Treatment Recommendations")
        
        guidance = self.cdss.generate_clinical_guidance(
            patient_data,
            diagnosis.diagnosis if diagnosis else "confirmed_pneumonia"
        )
        
        print(f"Diagnosis: {guidance['diagnosis']}")
        print(f"\nTreatment Options:")
        for i, treatment in enumerate(guidance['recommended_treatments'][:3], 1):
            print(f"\n  {i}. {treatment['name']}")
            print(f"     Medication: {treatment['medication']}")
            print(f"     Dosage: {treatment['dosage']} {treatment['frequency']}")
            print(f"     Efficacy: {treatment['efficacy']*100:.0f}%")
            print(f"     Priority: {treatment['priority']}")
        
        if guidance['drug_interactions']:
            self.print_section("Drug Interactions Warning")
            for interaction in guidance['drug_interactions']:
                print(f"  ⚠ {interaction['medications']}: {interaction['description']}")
        
        if guidance['allergy_conflicts']:
            self.print_section("Allergy Conflicts Warning")
            for conflict in guidance['allergy_conflicts']:
                print(f"  ⚠ {conflict['medication']}: CONTRAINDICATED")
        
        self.print_section("Follow-up & Prognosis")
        print(f"Follow-up: {guidance['follow_up']}")
        print(f"Prognosis: {guidance['prognosis']}")
    
    def demo_adversarial_search(self):
        """Demo: Adversarial search for treatment planning."""
        self.print_header("DEMO 4: ADVERSARIAL SEARCH (MINIMAX)")
        
        patient = self.engine.patients['DEM002']
        
        print(f"\nPatient: {patient.name}")
        print(f"Condition: Fever {patient.temp_c}°C")
        print(f"\nSimulating clinician vs. disease progression...")
        
        initial_state = MedicalGameState(f"{patient.name}_fever_{patient.temp_c}C")
        
        # Regular Minimax
        self.print_section("Minimax Algorithm")
        mm = Minimax(max_depth=3)
        best_move, utility = mm.get_best_move(initial_state)
        
        print(f"Best Action (Clinician): {best_move}")
        print(f"Expected Utility: {utility:.2f}")
        print(f"Nodes Evaluated: {mm.nodes_evaluated}")
        
        # Alpha-Beta Pruning
        self.print_section("Alpha-Beta Pruning")
        ab = AlphaBetaMinimax(max_depth=3)
        best_move_ab, utility_ab = ab.get_best_move(initial_state)
        
        print(f"Best Action (Clinician): {best_move_ab}")
        print(f"Expected Utility: {utility_ab:.2f}")
        print(f"Nodes Evaluated: {ab.nodes_evaluated}")
        print(f"Nodes Pruned: {ab.nodes_pruned}")
        
        efficiency = 100 * (1 - ab.nodes_evaluated / mm.nodes_evaluated) if mm.nodes_evaluated > 0 else 0
        print(f"\nPruning Efficiency: {efficiency:.1f}%")
    
    def demo_lab_routing(self):
        """Demo: Optimize lab routing using GA."""
        self.print_header("DEMO 5: DIAGNOSTIC LAB ROUTING (GENETIC ALGORITHM)")
        
        labs = [
            "Blood Lab",
            "Imaging Center", 
            "Cardiology Specialist",
            "Main Hospital",
            "Urgent Care Clinic"
        ]
        
        print(f"\nOptimizing route for patient to visit {len(labs)} diagnostic locations...")
        
        try:
            patient_id = 'DEM001'
            routing = self.engine.optimize_lab_routing(patient_id, labs)
            
            print(f"\nOptimal Route:")
            for i, lab in enumerate(routing['optimal_order'], 1):
                print(f"  {i}. {lab}")
            
            print(f"\nTotal Distance: {routing['total_distance']:.2f} units")
            print(f"Route Efficiency: {routing['route_efficiency']:.4f}")
        except Exception as e:
            print(f"Error optimizing route: {str(e)}")
    
    def demo_logic_inference(self):
        """Demo: Logic inference for diagnosis verification."""
        self.print_header("DEMO 6: LOGIC INFERENCE & VERIFICATION")
        
        from logic.propositional import PropositionalLogic, Proposition, Sentence, Connective
        
        self.print_section("Building Clinical Knowledge Base")
        
        # Create propositions
        fever = Proposition("fever")
        cough = Proposition("cough")
        pneumonia = Proposition("pneumonia")
        antibiotics = Proposition("needs_antibiotics")
        
        # Create rules
        # Rule 1: fever AND cough → pneumonia
        rule1 = Sentence(
            Sentence(fever, Connective.AND, cough),
            Connective.IMPLIES,
            pneumonia
        )
        
        # Rule 2: pneumonia → needs_antibiotics
        rule2 = Sentence(pneumonia, Connective.IMPLIES, antibiotics)
        
        kb = [rule1, rule2]
        
        print(f"Knowledge Base:")
        for i, rule in enumerate(kb, 1):
            print(f"  Rule {i}: {rule}")
        
        self.print_section("Logical Inference")
        
        # Create observations
        observations = [
            Sentence(fever, None, None),
            Sentence(cough, None, None),
        ]
        
        full_kb = kb + observations
        
        print(f"Observations:")
        for obs in observations:
            print(f"  • {obs}")
        
        # Query: Does patient need antibiotics?
        query = Sentence(antibiotics, None, None)
        
        entails = PropositionalLogic.entails(full_kb, query)
        
        print(f"\nQuery: Patient needs antibiotics?")
        print(f"Result: {'YES (entailed by KB)' if entails else 'UNKNOWN'}")
    
    def run_all_demos(self):
        """Run all demonstrations."""
        print("\n" + "█" * 70)
        print("█" + " " * 68 + "█")
        print("█" + " " * 15 + "CLASSICAL MEDICAL AI SYSTEM - INTERACTIVE DEMO" + " " * 9 + "█")
        print("█" + " " * 68 + "█")
        print("█" * 70)
        
        try:
            self.demo_patient_registration()
            self.demo_search_algorithms()
            self.demo_clinical_support()
            self.demo_adversarial_search()
            self.demo_lab_routing()
            self.demo_logic_inference()
            
            self.print_header("DEMO COMPLETE")
            print("\n✓ All demonstrations completed successfully!")
            print("\nSummary of Features Demonstrated:")
            print("  1. Patient registration and clinical metric calculations")
            print("  2. Multiple search algorithms for diagnosis")
            print("  3. Clinical decision support with treatment recommendations")
            print("  4. Adversarial search for optimal treatment planning")
            print("  5. Genetic algorithm for lab routing optimization")
            print("  6. Logic inference for diagnosis verification")
            
        except Exception as e:
            print(f"\n✗ Error during demo: {str(e)}")
            import traceback
            traceback.print_exc()


def main():
    """Main entry point."""
    demo = DemoApplication()
    demo.run_all_demos()


if __name__ == "__main__":
    main()
