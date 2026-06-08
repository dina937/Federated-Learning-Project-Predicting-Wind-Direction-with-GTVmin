"""
main.py
=======
Main entry point for GTVMin federated learning project.

Orchestrates complete pipeline:
1. Data loading (21 FMI weather stations)
2. Training 4 experimental systems with alpha tuning
3. Result aggregation and comparison
4. Visualization and CSV export

Usage:
    python main.py              (from src/ directory)
    python src/main.py          (from project root)
"""

import sys
import traceback
from pathlib import Path

# Ensure current directory is in path
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

try:
    from main_training import run_complete_pipeline
    
    print("=" * 70)
    print("GTVMin Federated Learning - Complete Pipeline")
    print("=" * 70)
    print()
    
    # Run the complete pipeline
    run_complete_pipeline()
    
    print()
    print("=" * 70)
    print("[SUCCESS] Pipeline completed successfully!")
    print("=" * 70)
    
except Exception as e:
    print()
    print("=" * 70)
    print("[ERROR] Pipeline failed with exception:")
    print("=" * 70)
    print(f"\n{type(e).__name__}: {e}\n")
    print("Full traceback:")
    print("-" * 70)
    traceback.print_exc()
    print("-" * 70)
    sys.exit(1)
