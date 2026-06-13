from src.data_preprocessing import preprocess_data
from src.train_models import train_models
from src.evaluate_models import evaluate_model

def main():

    X_train, X_test, y_train, y_test = preprocess_data(
        "data/train.csv"
    )

    models = train_models(X_train, y_train)

    results = {}

    print("\n========== RESULTS ==========\n")

    for name, model in models.items():

        print("\n----------------------------")
        print(name)
        print("----------------------------")

        accuracy = evaluate_model(
            model,
            X_test,
            y_test
        )

        results[name] = accuracy

    print("\n========== FINAL RANKING ==========")

    for model_name, accuracy in sorted(
        results.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        print(
            f"{model_name}: {round(accuracy*100,2)}%"
        )

if __name__ == "__main__":
    main()