# AI425 – Soft Computing Course Projects

A collection of Python implementations, practical examples, and visualizations for the **AI425 – Soft Computing** course.

This repository is designed to help students understand the fundamental concepts of Fuzzy Logic through practical Python code, step-by-step examples, and visual demonstrations.

---

## 📚 Course Sections

### Section 01: Membership Functions

**Folder:** `section_01_membership_functions/`

**Topics Covered:**
- Triangular Membership Function.
- Trapezoidal Membership Function.
- Gaussian Membership Function.
- Fuzzification.
- Calculating Membership Degrees.

**Files:**
- `temperature_membership_functions.py`
- `temperature_membership_degree.py`

**Run:**
```bash
python section_01_membership_functions/temperature_membership_functions.py
python section_01_membership_functions/temperature_membership_degree.py
```

---

### Section 02: Fuzzy Logic and Relations

**Folder:** `section_02_logic_and_relations/`

**Topics Covered:**
- Basic Fuzzy Logic Concepts.
- Logical Operations and Relations.
- Cartesian Products.
- Crisp Relations and Relation Matrices.
- Boolean Composition.
- Max-Min Composition.
- Step-by-Step Max-Min Composition.
- Practical AI Matching Example.

**Files:**
- `logic_relations_and_composition_demo.py`
- `max_min_composition_step_by_step.py`

**Run:**
```bash
python section_02_logic_and_relations/logic_relations_and_composition_demo.py
python section_02_logic_and_relations/max_min_composition_step_by_step.py
```

---

### Section 03: Fuzzy Set Properties

**Folder:** `section_03_fuzzy_set_properties/`

**Topics Covered:**
- Support.
- Boundary.
- Crossover Point.
- Core.
- Bandwidth.
- Alpha-Cut.
- Strong Alpha-Cut.
- Cardinality.
- Relative Cardinality.
- Symmetry.
- Convexity.
- Fuzzy Singleton.

**Files:**
- `fuzzy_set_properties_demo.py`

**Run:**
```bash
python section_03_fuzzy_set_properties/fuzzy_set_properties_demo.py
```

---

### Section 04: Fuzzy Set Operations

**Folder:** `section_04_fuzzy_set_operations/`

**Topics Covered:**
- Fuzzy Set Complement.
- Fuzzy Set Union.
- Fuzzy Set Intersection.
- Algebraic Product.
- Algebraic Sum.
- Bounded Sum.
- Bounded Difference.
- Discrete Fuzzy Set Operations.
- Triangular Membership Functions.
- Visualization of Fuzzy Operations.
- Student Practice Examples.

**Files:**
- `fuzzy_operations.py`
- `discrete_fuzzy_set_operations.py`
- `triangular_membership_function.py`
- `visualize_fuzzy_operations.py`
- `student_practice.py`

**Run:**
```bash
python section_04_fuzzy_set_operations/fuzzy_operations.py
python section_04_fuzzy_set_operations/discrete_fuzzy_set_operations.py
python section_04_fuzzy_set_operations/triangular_membership_function.py
python section_04_fuzzy_set_operations/visualize_fuzzy_operations.py
python section_04_fuzzy_set_operations/student_practice.py
```

---

### Section 05: Fuzzy Relations and Max-Min Composition

**Folder:** `section_05_fuzzy_relations/`

**Topics Covered:**
- Crisp Relations.
- Cartesian Products.
- Crisp Relation Matrices.
- Fuzzy Relation Operations:
  - Union.
  - Intersection.
  - Complement.
- Max-Min Composition.
- Step-by-Step Max-Min Composition.
- Vectorized Max-Min Composition using NumPy.
- Practical Application: Plant-Disease-Symptom Relations.
- Fuzzy Cartesian Product.
- Fuzzy Relation Heatmap Visualization.

**Main File:**
- `section5_fuzzy_relations_code.py`

**Run:**
```bash
python section_05_fuzzy_relations/section5_fuzzy_relations_code.py
```

**Requirements:**
- NumPy
- Matplotlib

---

### Section 06: Fuzzy Propositions, Rules and Inference

**Folder:** `section_06_fuzzy_propositions_rules_inference/`

This section covers fuzzy propositions, logical connectives, fuzzy rules, implication methods, and fuzzy inference through practical Python examples.

**Topics Covered:**

**1. Fuzzy Logical Connectives**
- Fuzzy NOT.
- Fuzzy AND.
- Fuzzy OR.
- Fuzzy Implication.
- Fuzzy Equivalence.

**2. Two-Dimensional Membership Functions**
- Modeling the proposition "Much Greater Than".
- Generating membership values using NumPy.

**3. Fuzzy Rules as Relations**
- Representing fuzzy IF-THEN rules as relations.
- Mamdani Implication.
- Larsen Implication.
- Zadeh Max-Min Implication.
- Goguen Implication.

**4. Advanced Fuzzy Rules**
- Zadeh Max-Min Rule.
- IF-THEN-ELSE Fuzzy Rules.

**5. Fuzzy Inference**
- Generalized Modus Ponens (GMP).
- Generalized Modus Tollens (GMT).
- Max-Min Composition for Fuzzy Inference.

**6. Practical Application: Temperature-Based Fan Speed Control**
- Defining Hot Temperature Membership Function.
- Defining Fast Fan Speed Membership Function.
- Calculating Firing Strength.
- Mamdani Inference (Clipping).
- Larsen Inference (Scaling).
- Visual Comparison of the Outputs.

**Files:**

- `section6_fuzzy_rules_inference_code.py`
  - Full version with detailed explanations and examples.
- `section6_code_short.py`
  - Short version for quick review and practical implementation.

**Run the Full Version:**
```bash
python section_06_fuzzy_propositions_rules_inference/section6_fuzzy_rules_inference_code.py
```

**Run the Short Version:**
```bash
python section_06_fuzzy_propositions_rules_inference/section6_code_short.py
```

**Requirements:**
- NumPy
- Matplotlib

---

## 📁 Project Structure

```text
soft-computing-course-projects/
│
├── section_01_membership_functions/
│   ├── temperature_membership_functions.py
│   └── temperature_membership_degree.py
│
├── section_02_logic_and_relations/
│   ├── logic_relations_and_composition_demo.py
│   └── max_min_composition_step_by_step.py
│
├── section_03_fuzzy_set_properties/
│   └── fuzzy_set_properties_demo.py
│
├── section_04_fuzzy_set_operations/
│   ├── fuzzy_operations.py
│   ├── discrete_fuzzy_set_operations.py
│   ├── triangular_membership_function.py
│   ├── visualize_fuzzy_operations.py
│   └── student_practice.py
│
├── section_05_fuzzy_relations/
│   └── section5_fuzzy_relations_code.py
│
├── section_06_fuzzy_propositions_rules_inference/
│   ├── section6_fuzzy_rules_inference_code.py
│   └── section6_code_short.py
│
├── README.md
├── REVIEW_REPORT.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Fadyesam/soft-computing-course-projects.git
```

### 2. Navigate to the Project Directory

```bash
cd soft-computing-course-projects
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

**Activate on Windows:**
```bash
venv\Scripts\activate
```

**Activate on macOS/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📦 Requirements

The project uses the following Python libraries:

- **NumPy:** Numerical computations and array operations.
- **Matplotlib:** Data visualization and plotting.
- **Scikit-Fuzzy:** Fuzzy logic operations and related tools.

Install all dependencies using:

```bash
pip install numpy matplotlib scikit-fuzzy
```

---

## ▶️ Running the Projects

Each section contains independent Python scripts.

To run a specific example, navigate to the project root directory and execute the corresponding command.

Example:

```bash
python section_01_membership_functions/temperature_membership_functions.py
```

Some scripts generate plots using Matplotlib. Make sure your Python environment supports displaying graphical windows.

---

## 🎯 Learning Objectives

By completing these practical sections, students will be able to:

- Understand and implement different membership functions.
- Calculate membership degrees and perform fuzzification.
- Apply fuzzy logical operations.
- Analyze fuzzy set properties.
- Perform fuzzy set operations.
- Represent and manipulate fuzzy relations.
- Implement Max-Min Composition.
- Construct fuzzy propositions and IF-THEN rules.
- Apply fuzzy implication methods.
- Understand Generalized Modus Ponens and Generalized Modus Tollens.
- Build simple fuzzy inference applications using Python.

---

## 👨‍💻 Author

**Eng. Fady Esam**

AI Teaching Assistant | Flutter Developer

GitHub: [Fadyesam](https://github.com/Fadyesam)

---

## 📌 Notes

- Each section is organized into separate Python files for easier understanding and execution.
- Students are encouraged to read the source code and experiment with different input values.
- NumPy and Matplotlib are used for numerical calculations and visualization.
- Sections 05 and 06 use NumPy and Matplotlib without requiring Scikit-Fuzzy.

---

**AI425 – Soft Computing Course Projects**  
*Learning Fuzzy Logic through Practical Implementation.*