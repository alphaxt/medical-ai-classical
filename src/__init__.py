"""
Medical AI Classical System - Main Package
Classical AI algorithms for medical diagnosis and clinical decision support.
"""

__version__ = "0.1.0"
__author__ = "AI Researcher & Instructor"
__description__ = "14-Week Classical AI Medical Diagnosis System"

# Import main submodules
from . import utils
from . import search
from . import adversarial
from . import genetic
from . import logic

__all__ = [
    'utils',
    'search',
    'adversarial',
    'genetic',
    'logic',
]
