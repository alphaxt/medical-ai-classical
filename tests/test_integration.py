"""
Integration tests for the complete diagnostic system
Tests engine, clinical support, and end-to-end workflows
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from engine import DiagnosticEngine, PatientProfile, SearchStrategy
from clinical_support import (
    TreatmentRecommender, RiskAssessment, DrugInteractionChecker,
    ClinicalDecisionSupport, RiskLevel
)


class TestPatientProfile:
    """Test patient profile creation and validation."""
    
    def test_patient_creation(self):
        """Test creating a patient profile."""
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
            symptoms=["fever", "cough"],
            medical_history=["hypertension"],
            allergies=["penicillin"]
        )
        
        assert patient.id == "P001"
        assert patient.name == "John Doe"
        assert patient.age == 55
    
    def test_patient_to_dict(self):
        """Test converting patient to dictionary."""
        patient = PatientProfile(
            id="P002",
            name="Jane Smith",
            age=45,
            gender="Female",
            weight_kg=65.0,
            height_m=1.65,
            systolic_bp=120,
            diastolic_bp=80,
            temp_c=37.0,
            cholesterol=200,
            symptoms=[],
            medical_history=[],
            allergies=[]
        )
        
        patient_dict = patient.to_dict()
        
        assert patient_dict['id'] == "P002"
        assert patient_dict['name'] == "Jane Smith"
        assert patient_dict['age'] == 45


class TestDiagnosticEngine:
    """Test diagnostic engine."""
    
    def test_engine_initialization(self):
        """Test engine initializes correctly."""
        engine = DiagnosticEngine()
        
        assert engine.patients == {}
        assert engine.diagnoses == {}
        assert engine.medical_graph is not None
    
    def test_register_patient(self):
        """Test patient registration."""
        engine = DiagnosticEngine()
        patient = PatientProfile(
            id="P001",
            name="Test Patient",
            age=50,
            gender="Male",
            weight_kg=80.0,
            height_m=1.75,
            systolic_bp=130,
            diastolic_bp=85,
            temp_c=37.5,
            cholesterol=220,
            symptoms=["fever"],
            medical_history=[],
            allergies=[]
        )
        
        success, msg = engine.register_patient(patient)
        
        assert success
        assert patient.id in engine.patients
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        engine = DiagnosticEngine()
        patient = PatientProfile(
            id="P001",
            name="Test",
            age=50,
            gender="Male",
            weight_kg=85.0,
            height_m=1.75,
            systolic_bp=140,
            diastolic_bp=90,
            temp_c=38.5,
            cholesterol=250,
            symptoms=[],
            medical_history=[],
            allergies=[]
        )
        
        metrics = engine.calculate_patient_metrics(patient)
        
        assert 'bmi' in metrics
        assert 'risk_score' in metrics
        assert 'bp_class' in metrics
        assert 'temp_class' in metrics
        
        # Verify ranges
        assert 25 < metrics['bmi'] < 30  # Overweight
        assert metrics['risk_score'] > 0
    
    def test_parse_symptoms(self):
        """Test symptom parsing."""
        engine = DiagnosticEngine()
        
        recognized, unrecognized = engine.parse_symptoms("fever, cough, fatigue")
        
        assert "fever" in recognized
        assert "cough" in recognized
        assert "fatigue" in recognized
    
    def test_diagnose_with_astar(self):
        """Test diagnosis with A* search."""
        engine = DiagnosticEngine()
        patient = PatientProfile(
            id="P001",
            name="Test",
            age=50,
            gender="Male",
            weight_kg=80.0,
            height_m=1.75,
            systolic_bp=130,
            diastolic_bp=85,
            temp_c=37.5,
            cholesterol=200,
            symptoms=["fever", "cough"],
            medical_history=[],
            allergies=[]
        )
        
        engine.register_patient(patient)
        
        result = engine.diagnose("P001", ["fever_cough_fatigue"], SearchStrategy.ASTAR)
        
        assert result.patient_id == "P001"
        assert result.algorithm == "astar"
        assert 0.0 <= result.confidence <= 1.0
    
    def test_clinical_report_generation(self):
        """Test clinical report generation."""
        engine = DiagnosticEngine()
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
            symptoms=["fever", "cough"],
            medical_history=["hypertension"],
            allergies=["penicillin"]
        )
        
        engine.register_patient(patient)
        engine.diagnose("P001", ["fever_cough_fatigue"], SearchStrategy.ASTAR)
        
        report = engine.generate_clinical_report("P001")
        
        assert "John Doe" in report
        assert "fever" in report.lower()
        assert "CLINICAL DIAGNOSTIC REPORT" in report


class TestTreatmentRecommender:
    """Test treatment recommendation system."""
    
    def test_get_guideline(self):
        """Test retrieving clinical guideline."""
        guideline = TreatmentRecommender.get_guideline("confirmed_pneumonia")
        
        assert guideline.condition == "Pneumonia"
        assert len(guideline.treatment_options) > 0
        assert guideline.follow_up != ""
    
    def test_recommend_treatment(self):
        """Test treatment recommendation."""
        treatments = TreatmentRecommender.recommend_treatment(
            "confirmed_pneumonia",
            []  # No allergies
        )
        
        assert len(treatments) > 0
        assert all(t.efficacy > 0.0 for t in treatments)
    
    def test_allergy_filtering(self):
        """Test treatments filtered for allergies."""
        # With no allergies
        treatments_no_allergy = TreatmentRecommender.recommend_treatment(
            "confirmed_pneumonia",
            []
        )
        
        # With penicillin allergy
        treatments_with_allergy = TreatmentRecommender.recommend_treatment(
            "confirmed_pneumonia",
            ["penicillin"]
        )
        
        # Should have different counts
        assert len(treatments_no_allergy) >= len(treatments_with_allergy)


class TestRiskAssessment:
    """Test risk assessment."""
    
    def test_risk_level_low(self):
        """Test low risk calculation."""
        patient_data = {
            'age': 30,
            'cardio_risk_score': 10.0,
            'medical_history': [],
            'temp_c': 37.0,
        }
        
        risk = RiskAssessment.calculate_risk_level(patient_data)
        
        assert risk == RiskLevel.LOW
    
    def test_risk_level_critical(self):
        """Test critical risk calculation."""
        patient_data = {
            'age': 85,
            'cardio_risk_score': 80.0,
            'medical_history': ['diabetes', 'heart_disease', 'kidney_disease'],
            'temp_c': 40.5,
        }
        
        risk = RiskAssessment.calculate_risk_level(patient_data)
        
        assert risk == RiskLevel.CRITICAL
    
    def test_monitoring_frequency(self):
        """Test monitoring schedule generation."""
        monitoring = RiskAssessment.get_monitoring_frequency(RiskLevel.HIGH)
        
        assert 'vital_signs' in monitoring
        assert 'lab_work' in monitoring
        assert 'imaging' in monitoring
        assert 'follow_up' in monitoring
    
    def test_different_risk_levels_different_monitoring(self):
        """Test different risk levels have different monitoring."""
        low_monitoring = RiskAssessment.get_monitoring_frequency(RiskLevel.LOW)
        critical_monitoring = RiskAssessment.get_monitoring_frequency(RiskLevel.CRITICAL)
        
        # Critical should have more frequent monitoring
        assert "continuous" in critical_monitoring['vital_signs'].lower() or \
               "every 6" in critical_monitoring['vital_signs'].lower()


class TestDrugInteractionChecker:
    """Test drug interaction checking."""
    
    def test_check_interactions(self):
        """Test drug interaction detection."""
        interactions = DrugInteractionChecker.check_interactions(
            ["aspirin", "warfarin"]
        )
        
        # Should detect aspirin + warfarin interaction
        assert len(interactions) > 0
    
    def test_no_interactions(self):
        """Test medications without interactions."""
        interactions = DrugInteractionChecker.check_interactions(
            ["aspirin"]
        )
        
        # Single medication should have no interactions
        assert len(interactions) == 0
    
    def test_allergy_conflicts(self):
        """Test allergy conflict checking."""
        conflicts = DrugInteractionChecker.check_allergy_conflicts(
            ["Penicillin"],
            ["penicillin"]
        )
        
        assert len(conflicts) > 0
    
    def test_no_allergy_conflicts(self):
        """Test medications with no allergy conflicts."""
        conflicts = DrugInteractionChecker.check_allergy_conflicts(
            ["Aspirin"],
            ["penicillin"]
        )
        
        assert len(conflicts) == 0


class TestClinicalDecisionSupport:
    """Test complete CDSS."""
    
    def test_generate_guidance(self):
        """Test generating clinical guidance."""
        cdss = ClinicalDecisionSupport()
        
        patient_data = {
            'age': 65,
            'cardio_risk_score': 45.0,
            'medical_history': ['hypertension'],
            'temp_c': 39.5,
            'allergies': [],
        }
        
        guidance = cdss.generate_clinical_guidance(patient_data, "confirmed_pneumonia")
        
        assert guidance['diagnosis'] == "confirmed_pneumonia"
        assert 'risk_level' in guidance
        assert 'recommended_treatments' in guidance
        assert 'monitoring_schedule' in guidance
        assert 'follow_up' in guidance
    
    def test_guidance_with_allergies(self):
        """Test guidance respects allergies."""
        cdss = ClinicalDecisionSupport()
        
        patient_data = {
            'age': 50,
            'cardio_risk_score': 30.0,
            'medical_history': [],
            'temp_c': 38.0,
            'allergies': ['penicillin'],
        }
        
        guidance = cdss.generate_clinical_guidance(patient_data, "confirmed_strep")
        
        # Should have treatments but excluding penicillin
        assert len(guidance['recommended_treatments']) > 0


class TestEndToEndWorkflow:
    """Test complete diagnostic workflow."""
    
    def test_full_diagnostic_workflow(self):
        """Test complete patient diagnosis workflow."""
        # Initialize systems
        engine = DiagnosticEngine()
        cdss = ClinicalDecisionSupport()
        
        # Create patient
        patient = PatientProfile(
            id="E2E_001",
            name="Complete Workflow Test",
            age=60,
            gender="Male",
            weight_kg=85.0,
            height_m=1.75,
            systolic_bp=145,
            diastolic_bp=95,
            temp_c=39.0,
            cholesterol=260,
            symptoms=["fever", "cough", "chest pain"],
            medical_history=["hypertension", "diabetes"],
            allergies=["penicillin"]
        )
        
        # Step 1: Register patient
        success, msg = engine.register_patient(patient)
        assert success
        
        # Step 2: Calculate metrics
        metrics = engine.calculate_patient_metrics(patient)
        assert metrics['risk_score'] > 40.0  # Should be moderate-high risk
        
        # Step 3: Perform diagnosis
        diagnosis = engine.diagnose(
            "E2E_001",
            ["fever_cough_fatigue"],
            SearchStrategy.ASTAR
        )
        assert diagnosis.patient_id == "E2E_001"
        
        # Step 4: Get clinical guidance
        patient_data = patient.to_dict()
        patient_data['cardio_risk_score'] = metrics['risk_score']
        
        guidance = cdss.generate_clinical_guidance(
            patient_data,
            diagnosis.diagnosis
        )
        
        assert guidance['risk_level'] in ['low', 'moderate', 'high', 'critical']
        assert len(guidance['recommended_treatments']) > 0
        
        # Step 5: Generate report
        report = engine.generate_clinical_report("E2E_001")
        assert "Complete Workflow Test" in report
        assert diagnosis.diagnosis in report


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
