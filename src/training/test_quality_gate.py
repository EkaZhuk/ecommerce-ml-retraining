
from quality_gate import quality_gate


production = {
    "ROC-AUC": 0.9330,
    "F1-score": 0.6768,
}

# Scenario 1: Candidate is better
candidate_better = {
    "ROC-AUC": 0.9400,
    "F1-score": 0.6900,
}

# Scenario 2: Candidate is identical
candidate_equal = {
    "ROC-AUC": 0.9330,
    "F1-score": 0.6768,
}

# Scenario 3: Candidate is worse
candidate_worse = {
    "ROC-AUC": 0.9200,
    "F1-score": 0.6500,
}

print("\nTEST 1: Better candidate")
print("Result:", quality_gate(production, candidate_better))

print("\nTEST 2: Identical candidate")
print("Result:", quality_gate(production, candidate_equal))

print("\nTEST 3: Worse candidate")
print("Result:", quality_gate(production, candidate_worse))
