"""
Master test runner for all test suites
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import all test modules
from test_week1_basics import *
from test_search_algorithms import *
from test_integration import *


def run_all_tests():
    """Run all tests and generate report."""
    import unittest
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestBMICalculation,
        TestRiskScoring,
        TestBloodPressure,
        TestTemperature,
        TestPatientValidation,
        TestSymptomParser,
        TestLabResultParser,
        TestMedicationParser,
        TestMedicalStateGraph,
        TestBreadthFirstSearch,
        TestDepthLimitedSearch,
        TestUniformCostSearch,
        TestIterativeDeepeningSearch,
        TestInformedSearch,
        TestHillClimbing,
        TestAlgorithmComparison,
        TestPatientProfile,
        TestDiagnosticEngine,
        TestTreatmentRecommender,
        TestRiskAssessment,
        TestDrugInteractionChecker,
        TestClinicalDecisionSupport,
        TestEndToEndWorkflow,
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests Run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("=" * 70)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
