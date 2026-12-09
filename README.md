# Rule-Based AI on the Car Evaluation Dataset (CPU5006-20, SA1)

This repository compares two rule-based AI systems on the Car Evaluation dataset:

1. **Expert rule system**: 16 hand-written IF-THEN rules with two-stage forward chaining (PRICE and COMFORT are derived first, then the class).
2. **Sequential covering**: a simplified CN2-style rule induction system using Laplace-corrected precision.

## Files

- `car_rule_based_experiment.py`: both algorithms, evaluation and rule listing
- `car_evaluation.csv`: dataset (1,728 cars, six categorical attributes, four classes)
- `results.txt`: output of the last run (metrics, confusion matrices, learned rules)

## How to run

```
pip install pandas scikit-learn
python car_rule_based_experiment.py
```

The script uses a stratified 80/20 split with random seed 42 and writes `results.txt`.

## Use of AI tools

Claude (Anthropic, 2026) was used to help structure the script and to draft the initial set of expert rules. I reviewed the code and the rules, ran the experiment myself, and take responsibility for the results.
- `errors_expert.csv` and `errors_induced.csv`: test cars misclassified by each system