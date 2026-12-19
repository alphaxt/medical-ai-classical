# Classical Medical Diagnosis & Clinical Decision Support AI System

A modular, from-scratch implementation of classical artificial intelligence algorithms for medical diagnosis and clinical decision support.

**Project information page:** [https://alphaxt.github.io/medical-ai-classical/](https://alphaxt.github.io/medical-ai-classical/)

GitHub Pages only hosts static files; it cannot run this Python application. Deploy the Flask app to Railway (or another Python host) to get an interactive application URL.

## 🎯 Algorithms Implemented

**Search**: BFS, DLS, UCS, IDS, Greedy, Best-First, A*, IDA*, Hill Climbing (5 variants)  
**Adversarial**: Minimax, Alpha-Beta Pruning, Expecti-Minimax  
**Evolutionary**: Genetic Algorithm (TSP optimization)  
**Logic**: Propositional logic with inference engines

---

## 🏗️ Project Structure

```
medical_ai_classical/
├── src/                              # Production source code
│   ├── utils/                        # Utilities (validators, parsers, decorators)
│   ├── search/                       # Search algorithms
│   ├── adversarial/                  # Adversarial search (Minimax, Alpha-Beta)
│   ├── genetic/                      # Genetic algorithms (TSP)
│   ├── logic/                        # Propositional logic & inference
│   ├── engine.py                     # Core medical diagnosis engine
│   ├── clinical_support.py           # Clinical decision support system
│   └── demo.py                       # Demonstration & examples
│
├── tests/                            # 70+ unit & integration tests
│   ├── test_utilities_basics.py      # Utilities, validators, decorators
│   ├── test_search_algorithms.py     # All search & local search algorithms
│   ├── test_integration.py           # End-to-end integration tests
│   └── run_all_tests.py              # Complete test runner
│
├── notebooks/
│   └── project_guide.ipynb           # Complete interactive guide (all modules)
│
├── docs/                             # Documentation
│   ├── README.md                     # Quick overview
│   ├── QUICK_START.md                # 5-minute setup guide
│   ├── PROJECT_OVERVIEW.md           # Architecture & design
│   └── DOCUMENTATION.md              # Comprehensive reference
│
├── requirements.txt                  # Python dependencies
└── [config & data files]
```
---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

```bash
# Navigate to project directory
cd medical_ai_classical

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sys; print(f'Python {sys.version}')"
python -c "from src.search.uninformed import BreadthFirstSearch; print('✓ Installation OK')"
```

### Run Tests

```bash
# Run all tests (70+ total)
python tests/run_all_tests.py

# Or use pytest
pytest tests/ -v
```

### Run the web application

```bash
python app.py
```

Open `http://localhost:5000` in your browser. The demo supports sample-profile registration, clinical metric calculations, diagnostic search, and example clinical guidance. Do not enter real patient information.

### Deploy the web application on Railway

1. Create a Railway project and deploy this GitHub repository.
2. Railway uses `railway.toml` to install dependencies and start the Flask app with Gunicorn.
3. In the Railway service's **Settings → Networking**, generate a public domain.
4. Open that Railway domain for the interactive application. The `github.io` URL remains a static project-information page.

### View Documentation

- **Quick reference**: `QUICK_START.md`
- **Architecture details**: `PROJECT_OVERVIEW.md`
- **Complete API reference**: `DOCUMENTATION.md`
- **Interactive guide**: `notebooks/project_guide.ipynb`

---

## 📚 Core Modules & Algorithms

### Utilities
- **Validators**: BMI calculation, risk scoring, vital sign validation
- **Parsers**: Symptom parsing, lab result interpretation, patient data loading
- **Decorators**: Performance timing, logging, memoization, retry logic

### Search Algorithms
- **Uninformed Search**: Exhaustive exploration (BFS, DLS, UCS, IDS)
- **Informed Search**: Heuristic-guided search (Greedy, Best-First, A*, IDA*)
- **Local Search**: Hill Climbing with 5+ variants, plateau detection, random restart

### Adversarial Search
- **Game Trees**: Minimax algorithm for optimal play
- **Optimization**: Alpha-Beta pruning reduces computation by 90%+
- **Probabilistic**: Expecti-Minimax for uncertain outcomes

### Evolutionary Algorithms
- **Genetic Algorithm**: Population-based optimization
- **TSP Application**: Optimal diagnostic lab routing
- **Genetic Operators**: Selection, crossover, mutation with fitness-based evolution

### Knowledge Representation & Reasoning
- **Propositional Logic**: Syntax, semantics, truth tables, CNF conversion
- **Inference Engines**: Modus Ponens, Resolution, And-Elimination
- **Clinical Applications**: Medical rule bases, contraindication detection

---

## 🏥 Medical Application Domains

### 1. **Diagnostic Reasoning**
- Symptom → Disease inference via search
- Multi-step diagnostic pathways with test costs
- Handle uncertainty and incomplete information

### 2. **Clinical Decision Trees**
- Treatment selection (Minimax: clinician vs. disease progression)
- Optimal test sequencing (TSP for lab routing)
- Risk stratification

### 3. **Knowledge Management**
- Clinical guidelines as logical rules
- Inference for contraindication detection
- Transparency: every decision step is explainable

### 4. **Educational Value**
- Understand AI fundamentals without DL complexity
- Inspect every algorithm step (no black boxes)
- Apply classical AI to real medical problems

---

## 📖 Usage Examples
## 📖 Usage Examples

### Example 1: Patient Metrics & Risk Assessment

```python
from src.utils.validators import calculate_bmi, classify_bmi, calculate_risk_score

patient = {
    'weight_kg': 85.0,
    'height_m': 1.80,
    'age': 45,
    'systolic_bp': 140,
    'diastolic_bp': 90,
    'cholesterol': 220
}

# Calculate BMI
bmi = calculate_bmi(patient['weight_kg'], patient['height_m'])
print(f"BMI: {bmi:.2f} ({classify_bmi(bmi)})")

# Calculate cardiovascular risk
risk = calculate_risk_score(
    patient['age'],
    patient['systolic_bp'],
    patient['diastolic_bp'],
    patient['cholesterol']
)
print(f"Risk Score: {risk:.2f}/100")
```

### Example 2: Parse Patient Symptoms

```python
from src.utils.parsers import SymptomParser

# Parse and validate symptoms
symptoms, unrecognized = SymptomParser.parse_symptom_input(
    "fever, cough, fatigue, chest pain"
)
print(f"Recognized: {symptoms}")
print(f"Unrecognized: {unrecognized}")
```

### Example 3: Search-Based Diagnostic Reasoning

```python
from src.search.uninformed import BreadthFirstSearch
from src.search.informed import AStarSearch

# Use BFS for uninformed exploration
bfs = BreadthFirstSearch(medical_graph)
path, cost = bfs.search(start='symptoms', goal='pneumonia')
print(f"BFS Path: {path}, Cost: {cost}")

# Use A* for efficient heuristic search
a_star = AStarSearch(medical_graph, heuristic_func)
path, cost = a_star.search(start='symptoms', goal='pneumonia')
print(f"A* Path: {path}, Cost: {cost}")
```

### Example 4: Adversarial Clinical Decision-Making

```python
from src.adversarial.minimax import MinimaxGame

# Model clinical decision as game
# Clinician (Max) vs Disease progression (Min)
game = MinimaxGame(game_tree, depth=4)
best_treatment = game.minimax(root_node, depth=4, is_maximizing=True)
print(f"Optimal Treatment: {best_treatment}")
```

### Example 5: Genetic Algorithm for Test Optimization

```python
from src.genetic.ga_tsp import GeneticAlgorithm

# Find optimal order for diagnostic tests (TSP)
ga = GeneticAlgorithm(population_size=100, generations=500)
best_route, distance = ga.solve_tsp(test_locations)
print(f"Optimal test sequence: {best_route}")
print(f"Total distance: {distance:.2f}")
```

### Example 6: Logical Inference for Medical Rules

```python
from src.logic.inference_rules import InferenceEngine

# Create medical knowledge base
kb = KnowledgeBase()
kb.add_rule("Fever ∧ Cough ∧ SOB → Pneumonia")
kb.add_rule("Pneumonia → Prescribe_Antibiotics")

# Perform inference
engine = InferenceEngine(kb)
facts = {'Fever': True, 'Cough': True, 'SOB': True}
conclusions = engine.infer(facts)
print(f"Inferred diagnosis: {conclusions}")
```
---

## 🧪 Testing & Verification

Comprehensive test suite with 70+ tests covering all modules:

```bash
# Run all tests with summary
python tests/run_all_tests.py

# Run specific test module
python -m pytest tests/test_utilities_basics.py -v
python -m pytest tests/test_search_algorithms.py -v
python -m pytest tests/test_integration.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

**Current Status**: ✅ All 70+ tests passing (100% pass rate)

---

## 🎓 Key Features

✅ **10+ Classical AI Algorithms** — Search, adversarial, genetic, logic  
✅ **70+ Tests** — 100% pass rate, comprehensive coverage  
✅ **Production Code** — 5,200+ LOC, clean architecture, full documentation  
✅ **Explainable AI** — Every decision step is inspectable (no black boxes)  
✅ **Medical Focus** — Real diagnostic scenarios, clinical decision support  
✅ **Modular Design** — Independent algorithms, shareable utilities  
✅ **Well-Documented** — Docstrings, examples, comprehensive guides

---

## 💡 Why Classical AI for Medical Diagnosis?

- **Transparency**: Every step is inspectable and explainable
- **Regulatory**: Easier to validate and audit than ML models
- **Performance**: Search algorithms solve diagnostic problems efficiently
- **Maintenance**: Logic-based rules are easier to update than retraining models
- **Reliability**: Deterministic results for reproducible diagnosis support

## 🔧 Architecture Highlights

- **Modular**: Each algorithm is independently testable
- **Shared Utilities**: Validators, parsers, decorators across all modules
- **Production-Ready**: Error handling, logging, performance optimization
- **Extensible**: Add new algorithms or medical domains without refactoring

## 🚀 Future Extensions

- Fuzzy logic for approximate reasoning
- Constraint satisfaction problems (CSP) for treatment planning
- Bayesian networks for probabilistic diagnosis
- PDDL planning for multi-step treatment protocols
- EHR system integration
- Real-time clinical monitoring

## 📖 Documentation

- **README.md** — Overview & quick links (this file)
- **QUICK_START.md** — 5-minute setup and first run
- **PROJECT_OVERVIEW.md** — Architecture, algorithm details, design decisions
- **DOCUMENTATION.md** — Complete API reference, examples, troubleshooting

## 📧 Support & Questions

- **Algorithm theory**: See `DOCUMENTATION.md` and source docstrings
- **Implementation details**: Read code comments in `src/`
- **Medical accuracy**: Consult clinical guidelines (see PROJECT_OVERVIEW.md)
- **Testing/Debugging**: Enable verbose logging with `@log_decorator`

---

**Get Started**: Read `QUICK_START.md` → Run tests → Explore `src/` and notebooks
