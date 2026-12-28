
def quality_gate(
    production_metrics,
    candidate_metrics,
):
    """
    Compare a candidate model against the production model.

    Acceptance criteria:
    1. Candidate ROC-AUC must not be lower than Production.
    2. Candidate F1-score must not be lower than Production.
    3. At least one metric must improve.
    """

    production_auc = production_metrics["ROC-AUC"]
    production_f1 = production_metrics["F1-score"]

    candidate_auc = candidate_metrics["ROC-AUC"]
    candidate_f1 = candidate_metrics["F1-score"]

    print("\nQUALITY GATE")
    print("-" * 40)

    print(f"Production ROC-AUC: {production_auc:.4f}")
    print(f"Candidate ROC-AUC:  {candidate_auc:.4f}")

    print(f"Production F1:      {production_f1:.4f}")
    print(f"Candidate F1:       {candidate_f1:.4f}")

    auc_passed = candidate_auc >= production_auc
    f1_passed = candidate_f1 >= production_f1

    improved = (
        candidate_auc > production_auc
        or candidate_f1 > production_f1
    )

    if auc_passed and f1_passed and improved:
        decision = "ACCEPT"
        print("\nDecision: ACCEPT")
        print("Candidate model passed the Quality Gate.")

    else:
        decision = "REJECT"
        print("\nDecision: REJECT")

        if not auc_passed:
            print("Reason: ROC-AUC is lower than Production.")

        if not f1_passed:
            print("Reason: F1-score is lower than Production.")

        if not improved:
            print("Reason: Candidate model did not improve any metric.")

    return decision
