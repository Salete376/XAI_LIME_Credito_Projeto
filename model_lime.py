import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import os

def main():
    os.makedirs("outputs", exist_ok=True)

    df = pd.read_csv( r"C:\Users\samsung\Downloads\XAI_LIME_Credito_Projeto\data\german.data-numeric",
        header=None,
        sep=r"\s+"
    )
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    y = np.where(y == 1, 1, 0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Acurácia:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    class_names = ["Mau Crédito", "Bom Crédito"]

    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True,
        random_state=42
    )

    for i in [0,1,2]:
        exp = explainer.explain_instance(X_test[i], model.predict_proba, num_features=5)
        print(f"\\nExplicação LIME - Cliente {i+1}:")
        print(exp.as_list())
        fig = exp.as_pyplot_figure()
        plt.title(f"Explicação LIME - Cliente {i+1}")
        plt.tight_layout()
        plt.savefig(f"outputs/lime_explanation_client_{i+1}.png")
        plt.close()

if __name__ == "__main__":
    main()

def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("outputs/lime_explanations", exist_ok=True)  # <- aqui criamos a subpasta

    df = pd.read_csv(
        r"C:\Users\samsung\Downloads\XAI_LIME_Credito_Projeto\data\german.data-numeric",
        header=None,
        sep=r"\s+"
    )
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    y = np.where(y == 1, 1, 0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Acurácia:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    class_names = ["Mau Crédito", "Bom Crédito"]

    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True,
        random_state=42
    )

    for i in [0, 1, 2]:
        exp = explainer.explain_instance(X_test[i], model.predict_proba, num_features=5)
        print(f"\nExplicação LIME - Cliente {i+1}:")
        print(exp.as_list())
        fig = exp.as_pyplot_figure()
        plt.title(f"Explicação LIME - Cliente {i+1}")
        plt.tight_layout()
        plt.savefig(f"outputs/lime_explanations/lime_explanation_client_{i+1}.png")
        plt.close()
