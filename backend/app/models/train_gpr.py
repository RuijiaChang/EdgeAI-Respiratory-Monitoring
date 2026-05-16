from app.models.train_all import train_all_models


if __name__ == "__main__":
    print(train_all_models().query("rr_model == 'gpr_regression'").to_string(index=False))
