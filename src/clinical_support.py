"""
Clinical Decision Support System
Provides treatment recommendations, risk management, and clinical guidelines
"""

from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum


class RiskLevel(Enum):
    """Patient risk levels."""
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class TreatmentPriority(Enum):
    """Treatment priority levels."""
    ROUTINE = "routine"
    URGENT = "urgent"
    EMERGENCY = "emergency"


@dataclass
class Treatment:
    """Represents a treatment recommendation."""
    name: str
    medication: str
    dosage: str
    frequency: str
    duration: str
    contraindications: List[str]
    side_effects: List[str]
    efficacy: float  # 0-1
    priority: TreatmentPriority
    notes: str


@dataclass
class ClinicalGuideline:
    """Clinical guideline for a condition."""
    condition: str
    diagnostic_criteria: List[str]
    recommended_tests: List[str]
    treatment_options: List[Treatment]
    follow_up: str
    prognosis: str


class TreatmentRecommender:
    """Recommends treatments based on diagnosis and patient profile."""
    
    # Clinical guidelines database
    GUIDELINES = {
        "confirmed_pneumonia": ClinicalGuideline(
            condition="Pneumonia",
            diagnostic_criteria=["fever", "cough", "chest pain", "consolidation on CXR"],
            recommended_tests=["chest_xray", "blood_culture", "sputum_culture"],
            treatment_options=[
                Treatment(
                    name="Pneumonia - Bacterial Treatment",
                    medication="Amoxicillin-Clavulanate",
                    dosage="875mg/125mg",
                    frequency="Every 12 hours",
                    duration="7-10 days",
                    contraindications=["penicillin_allergy"],
                    side_effects=["nausea", "diarrhea"],
                    efficacy=0.85,
                    priority=TreatmentPriority.URGENT,
                    notes="First-line for community-acquired pneumonia"
                ),
                Treatment(
                    name="Pneumonia - Severe Treatment",
                    medication="Ceftriaxone",
                    dosage="1g IV",
                    frequency="Every 12 hours",
                    duration="10-14 days",
                    contraindications=["cephalosporin_allergy"],
                    side_effects=["allergic reaction", "diarrhea"],
                    efficacy=0.90,
                    priority=TreatmentPriority.URGENT,
                    notes="For severe or hospitalized patients"
                ),
            ],
            follow_up="Chest X-ray in 4-6 weeks to confirm resolution",
            prognosis="Good with appropriate antibiotics; mortality <5%"
        ),
        
        "confirmed_flu": ClinicalGuideline(
            condition="Influenza",
            diagnostic_criteria=["fever", "cough", "myalgia", "positive rapid flu test"],
            recommended_tests=["rapid_flu_test", "pcr_flu"],
            treatment_options=[
                Treatment(
                    name="Flu - Antiviral Treatment",
                    medication="Oseltamivir (Tamiflu)",
                    dosage="75mg",
                    frequency="Every 12 hours",
                    duration="5 days",
                    contraindications=["renal_impairment"],
                    side_effects=["nausea", "vomiting"],
                    efficacy=0.70,
                    priority=TreatmentPriority.URGENT,
                    notes="Most effective if started within 48 hours"
                ),
            ],
            follow_up="Symptoms should improve in 3-5 days",
            prognosis="Good; most patients recover within 1-2 weeks"
        ),
        
        "confirmed_covid": ClinicalGuideline(
            condition="COVID-19",
            diagnostic_criteria=["fever", "cough", "positive PCR test"],
            recommended_tests=["pcr_covid", "chest_xray", "d_dimer"],
            treatment_options=[
                Treatment(
                    name="COVID-19 - Mild",
                    medication="Supportive care",
                    dosage="N/A",
                    frequency="N/A",
                    duration="7-14 days",
                    contraindications=[],
                    side_effects=[],
                    efficacy=0.80,
                    priority=TreatmentPriority.ROUTINE,
                    notes="Isolation, rest, fluids, acetaminophen"
                ),
                Treatment(
                    name="COVID-19 - Moderate",
                    medication="Remdesivir",
                    dosage="200mg IV",
                    frequency="Daily",
                    duration="5 days",
                    contraindications=["renal_disease"],
                    side_effects=["infusion reactions"],
                    efficacy=0.75,
                    priority=TreatmentPriority.URGENT,
                    notes="For hospitalized patients with pneumonia"
                ),
            ],
            follow_up="Repeat PCR test after 5 days",
            prognosis="Mortality varies by age and comorbidities"
        ),
        
        "confirmed_strep": ClinicalGuideline(
            condition="Streptococcal Pharyngitis",
            diagnostic_criteria=["sore throat", "fever", "positive rapid strep test"],
            recommended_tests=["rapid_strep_test", "throat_culture"],
            treatment_options=[
                Treatment(
                    name="Strep Throat - First Line",
                    medication="Penicillin V",
                    dosage="500mg",
                    frequency="Every 6 hours",
                    duration="10 days",
                    contraindications=["penicillin_allergy"],
                    side_effects=["allergic reaction", "nausea"],
                    efficacy=0.95,
                    priority=TreatmentPriority.ROUTINE,
                    notes="Gold standard treatment"
                ),
                Treatment(
                    name="Strep Throat - Allergy Alternative",
                    medication="Erythromycin",
                    dosage="500mg",
                    frequency="Every 6 hours",
                    duration="10 days",
                    contraindications=["liver_disease"],
                    side_effects=["GI upset"],
                    efficacy=0.85,
                    priority=TreatmentPriority.ROUTINE,
                    notes="For penicillin-allergic patients"
                ),
            ],
            follow_up="Symptoms should improve in 24-48 hours",
            prognosis="Excellent; rare complications with treatment"
        ),
    }
    
    @staticmethod
    def get_guideline(diagnosis: str) -> ClinicalGuideline:
        """
        Get clinical guideline for diagnosis.
        
        Args:
            diagnosis: Confirmed diagnosis
        
        Returns:
            ClinicalGuideline object
        """
        return TreatmentRecommender.GUIDELINES.get(
            diagnosis,
            ClinicalGuideline(
                condition="Unknown",
                diagnostic_criteria=[],
                recommended_tests=[],
                treatment_options=[],
                follow_up="Consult specialist",
                prognosis="Unknown"
            )
        )
    
    @staticmethod
    def recommend_treatment(diagnosis: str, patient_allergies: List[str]) -> List[Treatment]:
        """
        Recommend treatments for diagnosis, filtered by patient allergies.
        
        Args:
            diagnosis: Confirmed diagnosis
            patient_allergies: List of patient allergies
        
        Returns:
            List of safe treatment recommendations
        """
        guideline = TreatmentRecommender.get_guideline(diagnosis)
        
        # Filter treatments to avoid contraindications
        safe_treatments = []
        for treatment in guideline.treatment_options:
            # Check for contraindications
            has_contraindication = any(
                allergy.lower() in ' '.join(treatment.contraindications).lower()
                for allergy in patient_allergies
            )
            
            if not has_contraindication:
                safe_treatments.append(treatment)
        
        # Sort by efficacy (descending)
        safe_treatments.sort(key=lambda t: t.efficacy, reverse=True)
        
        return safe_treatments


class RiskAssessment:
    """Patient risk assessment and stratification."""
    
    @staticmethod
    def calculate_risk_level(patient_data: Dict) -> RiskLevel:
        """
        Calculate overall risk level.
        
        Args:
            patient_data: Patient information dictionary
        
        Returns:
            RiskLevel enum
        """
        risk_score = 0.0
        
        # Age risk
        age = patient_data.get('age', 0)
        if age > 65:
            risk_score += 25.0
        elif age > 50:
            risk_score += 15.0
        
        # Cardiovascular risk
        cardio_risk = patient_data.get('cardio_risk_score', 0)
        risk_score += cardio_risk / 2
        
        # Comorbidities
        comorbidities = patient_data.get('medical_history', [])
        risk_score += len(comorbidities) * 10.0
        
        # Temperature (fever severity)
        temp = patient_data.get('temp_c', 37.0)
        if temp > 40:
            risk_score += 25.0
        elif temp > 39:
            risk_score += 15.0
        
        # Classify risk level
        if risk_score >= 70:
            return RiskLevel.CRITICAL
        elif risk_score >= 50:
            return RiskLevel.HIGH
        elif risk_score >= 30:
            return RiskLevel.MODERATE
        else:
            return RiskLevel.LOW
    
    @staticmethod
    def get_monitoring_frequency(risk_level: RiskLevel) -> Dict:
        """
        Get recommended monitoring frequency based on risk.
        
        Args:
            risk_level: Patient risk level
        
        Returns:
            Dictionary with monitoring recommendations
        """
        monitoring_schedules = {
            RiskLevel.LOW: {
                "vital_signs": "Every 24 hours",
                "lab_work": "Every 7 days",
                "imaging": "As needed",
                "follow_up": "1 week",
            },
            RiskLevel.MODERATE: {
                "vital_signs": "Every 12 hours",
                "lab_work": "Every 3-5 days",
                "imaging": "Every 7 days",
                "follow_up": "3-5 days",
            },
            RiskLevel.HIGH: {
                "vital_signs": "Every 6 hours",
                "lab_work": "Every 1-2 days",
                "imaging": "Every 2-3 days",
                "follow_up": "Daily",
            },
            RiskLevel.CRITICAL: {
                "vital_signs": "Continuous",
                "lab_work": "Every 12 hours",
                "imaging": "Daily",
                "follow_up": "Immediate",
            },
        }
        
        return monitoring_schedules.get(risk_level, {})


class DrugInteractionChecker:
    """Check for drug interactions."""
    
    # Known interactions database
    INTERACTIONS = {
        ("aspirin", "warfarin"): {
            "severity": "high",
            "description": "Increased bleeding risk",
            "recommendation": "Monitor INR closely; consider alternative"
        },
        ("metformin", "contrast_dye"): {
            "severity": "moderate",
            "description": "Risk of lactic acidosis",
            "recommendation": "Hold metformin 48 hours before and after contrast"
        },
        ("simvastatin", "clarithromycin"): {
            "severity": "high",
            "description": "Increased statin levels",
            "recommendation": "Use alternative antibiotic or statin"
        },
    }
    
    @staticmethod
    def check_interactions(medications: List[str]) -> List[Dict]:
        """
        Check for interactions between medications.
        
        Args:
            medications: List of medication names
        
        Returns:
            List of interaction warnings
        """
        interactions = []
        
        # Check all pairs
        for i, med1 in enumerate(medications):
            for med2 in medications[i+1:]:
                # Check both orders
                for pair in [(med1.lower(), med2.lower()), (med2.lower(), med1.lower())]:
                    if pair in DrugInteractionChecker.INTERACTIONS:
                        interaction = DrugInteractionChecker.INTERACTIONS[pair]
                        interactions.append({
                            "medications": f"{med1} + {med2}",
                            **interaction
                        })
        
        return interactions
    
    @staticmethod
    def check_allergy_conflicts(medications: List[str], allergies: List[str]) -> List[Dict]:
        """
        Check for medication-allergy conflicts.
        
        Args:
            medications: List of prescribed medications
            allergies: List of patient allergies
        
        Returns:
            List of allergy conflict warnings
        """
        conflicts = []
        
        for med in medications:
            for allergy in allergies:
                # Simple substring matching for demo
                if allergy.lower() in med.lower() or med.lower() in allergy.lower():
                    conflicts.append({
                        "medication": med,
                        "allergy": allergy,
                        "severity": "high",
                        "recommendation": "CONTRAINDICATED - Use alternative"
                    })
        
        return conflicts


class ClinicalDecisionSupport:
    """
    Main clinical decision support system.
    Integrates treatment recommendations, risk assessment, and drug checking.
    """
    
    def __init__(self):
        """Initialize CDSS."""
        self.treatment_recommender = TreatmentRecommender()
        self.risk_assessor = RiskAssessment()
        self.interaction_checker = DrugInteractionChecker()
    
    def generate_clinical_guidance(self, patient_data: Dict, diagnosis: str) -> Dict:
        """
        Generate comprehensive clinical guidance.
        
        Args:
            patient_data: Patient information
            diagnosis: Confirmed diagnosis
        
        Returns:
            Clinical guidance dictionary
        """
        # Get risk level
        risk_level = self.risk_assessor.calculate_risk_level(patient_data)
        
        # Get treatment recommendations
        treatments = self.treatment_recommender.recommend_treatment(
            diagnosis,
            patient_data.get('allergies', [])
        )
        
        # Get monitoring schedule
        monitoring = self.risk_assessor.get_monitoring_frequency(risk_level)
        
        # Check drug interactions
        medication_names = [t.medication for t in treatments]
        interactions = self.interaction_checker.check_interactions(medication_names)
        allergy_conflicts = self.interaction_checker.check_allergy_conflicts(
            medication_names,
            patient_data.get('allergies', [])
        )
        
        # Get clinical guideline
        guideline = self.treatment_recommender.get_guideline(diagnosis)
        
        return {
            'diagnosis': diagnosis,
            'risk_level': risk_level.value,
            'recommended_treatments': [
                {
                    'name': t.name,
                    'medication': t.medication,
                    'dosage': t.dosage,
                    'frequency': t.frequency,
                    'duration': t.duration,
                    'efficacy': t.efficacy,
                    'priority': t.priority.value,
                    'notes': t.notes,
                }
                for t in treatments
            ],
            'monitoring_schedule': monitoring,
            'drug_interactions': interactions,
            'allergy_conflicts': allergy_conflicts,
            'follow_up': guideline.follow_up,
            'prognosis': guideline.prognosis,
        }


if __name__ == "__main__":
    print("=" * 60)
    print("CLINICAL DECISION SUPPORT SYSTEM")
    print("=" * 60)
    
    # Example patient
    patient_data = {
        'age': 65,
        'cardio_risk_score': 45.0,
        'medical_history': ['hypertension', 'diabetes'],
        'temp_c': 39.5,
        'allergies': ['penicillin'],
    }
    
    cdss = ClinicalDecisionSupport()
    
    # Generate guidance for pneumonia
    print("\nGenerating guidance for Pneumonia...")
    guidance = cdss.generate_clinical_guidance(patient_data, "confirmed_pneumonia")
    
    print(f"\nDiagnosis: {guidance['diagnosis']}")
    print(f"Risk Level: {guidance['risk_level'].upper()}")
    
    print(f"\nRecommended Treatments:")
    for i, treatment in enumerate(guidance['recommended_treatments'], 1):
        print(f"  {i}. {treatment['name']}")
        print(f"     Medication: {treatment['medication']}")
        print(f"     Dosage: {treatment['dosage']}")
        print(f"     Efficacy: {treatment['efficacy']*100:.0f}%")
    
    print(f"\nMonitoring Schedule:")
    for key, value in guidance['monitoring_schedule'].items():
        print(f"  {key}: {value}")
    
    print(f"\nFollowup: {guidance['follow_up']}")
    print(f"Prognosis: {guidance['prognosis']}")
    
    if guidance['drug_interactions']:
        print(f"\n⚠ Drug Interactions Found:")
        for interaction in guidance['drug_interactions']:
            print(f"  {interaction['medications']}: {interaction['description']}")
    
    if guidance['allergy_conflicts']:
        print(f"\n⚠ Allergy Conflicts Found:")
        for conflict in guidance['allergy_conflicts']:
            print(f"  {conflict['medication']}: CONTRAINDICATED")
