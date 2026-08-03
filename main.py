import pickle
import os

MODEL_FILE = "spam_classifier.pkl"


def load_model():
    if not os.path.exists(MODEL_FILE):
        print("Model not found.")
        print("Run train_model.py first.")
        exit()

    with open(MODEL_FILE, "rb") as file:
        return pickle.load(file)


def predict_email(model, text):
    prediction = model.predict([text])[0]
    return prediction


def main():
    model = load_model()

    print("=" * 40)
    print("Spam Email Classifier")
    print("=" * 40)

    while True:
        email = input("\nEnter email text (or type 'quit'): ")

        if email.lower() == "quit":
            break

        result = predict_email(model, email)

        print(f"\nPrediction: {result.upper()}")

        if result == "spam":
            print("⚠️ This email is likely SPAM.")
        else:
            print("✅ This email appears SAFE.")


if __name__ == "__main__":
    main()