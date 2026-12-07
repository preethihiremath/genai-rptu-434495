# Assignment 1: Detecting Scientific Conflicts with Prompting

This repository contains the gold-label evaluation set, paper texts, prompting script, and model outputs for **Assignment 1 (Engineering with Generative AI, Winter Semester 2026/27)**.

## Repository Structure

```text
.
├── data/
│   ├── gold/
│   │   ├── vijaykumar-hiremath-pair1.json
│   │   ├── vijaykumar-hiremath-pair2.json
│   │   └── vijaykumar-hiremath-pair3.json
│   ├── pdfs/
│       ├── vijaykumar-hiremath-pair1_a.pdf
│       ├── vijaykumar-hiremath-pair1_b.pdf
│       ├── vijaykumar-hiremath-pair2_a.pdf
│       ├── vijaykumar-hiremath-pair2_b.pdf
│       ├── vijaykumar-hiremath-pair3_a.pdf
│       └── vijaykumar-hiremath-pair3_b.pdf
│   └── texts/
│       ├── vijaykumar-hiremath-pair1_a.txt
│       ├── vijaykumar-hiremath-pair1_b.txt
│       ├── vijaykumar-hiremath-pair2_a.txt
│       ├── vijaykumar-hiremath-pair2_b.txt
│       ├── vijaykumar-hiremath-pair3_a.txt
│       └── vijaykumar-hiremath-pair3_b.txt
├── outputs/
│   ├── vijaykumar-hiremath-pair*_zero_shot.json
│   ├── vijaykumar-hiremath-pair*_structured_comparison.json
│   └── results.csv
├── report/
│   ├─GenAI_Assignment_1_Report.pdf
├── index.py
└── README.md
```

## Setup

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install langchain-google-genai python-dotenv
   ```

2. **Configure your API key:**
   Create a `.env` file in the project root (make sure `.env` is listed in `.gitignore`):
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

## Usage

Run both prompting strategies (`zero_shot` and `structured_comparison`) across all three paper pairs using `gemini-2.5-flash` (`temperature=0`):

```bash
python index.py
```

You can also run a single pair or strategy:

```bash
python index.py --pair vijaykumar-hiremath-pair1 --strategy zero_shot
```

## Outputs

* One JSON file per `(pair_id, strategy)` is written to `outputs/`, containing `conflicting_claim`, `conflict_type`, and `explanation`.
* `outputs/results.csv` logs automatic `conflict_type` matching against `data/gold/` along with the manual `claim_correct` and `explanation_score` (1–5) evaluations.