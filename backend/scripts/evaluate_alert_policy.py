from app.evaluation.evaluate_all import evaluate_all


if __name__ == "__main__":
    summary = evaluate_all()
    print(summary["best_balanced_alert_policy"])
