from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd


class ModeloDiabetes:
    
    numericas = ["edad", "imc", "glucosa", "a1c"]
    
    categoricas = [
        "antecedente_familiar_diabetes",
        "fumador_actual",
        "hipertension_previa",
    ]
    variables = numericas + categoricas

    def __init__(self, modelo="linear", random_state=42):
        """Carga los datos y prepara el clasificador con su preprocesamiento."""
        self.random_state = random_state

        ruta_datos = Path(__file__).resolve().parent.parent / "datos" / "diabetes.csv"
        self.data = pd.read_csv(ruta_datos)

        if modelo == "linear":
            clasificador = LogisticRegression(max_iter=1000)
            transformar_numericas = StandardScaler()
        elif modelo == "forest":
            clasificador = RandomForestClassifier(
                n_estimators=50,
                random_state=random_state,
            )
            transformar_numericas = "passthrough" # acá se puede poner un standar scaler
        else:
            raise ValueError("Elegí 'linear' o 'forest'.")

        preprocesamiento = ColumnTransformer([
            ("numericas", transformar_numericas, self.numericas),
            ("categoricas", OneHotEncoder(drop="if_binary"), self.categoricas),
        ])

        self.modelo = Pipeline([
            ("preprocesamiento", preprocesamiento),
            ("clasificador", clasificador),
        ])

    def particionar_datos(self):
        """Separa los datos en 70 % para entrenamiento y 30 % para prueba, estratificados por clase."""
        X = self.data[self.numericas + self.categoricas]
        y = self.data["diabetes"]

        return train_test_split(
            X, y,
            test_size=0.30,
            stratify=y,
            random_state=self.random_state,
        )

    def entrenar_modelo(self):
        """Ajusta el clasificador con la partición de entrenamiento."""
        X_train, X_test, y_train, y_test = self.particionar_datos()
        self.modelo.fit(X_train, y_train)
        return self

    def predecir(self, X):
        """Devuelve la clase y el puntaje de un formulario, o las clases de un lote."""
        if isinstance(X, dict):
            fila = pd.DataFrame([X], columns=self.variables)
            clase = int(self.modelo.predict(fila)[0])
            indice_positivo = list(self.modelo.classes_).index(1)
            score = float(self.modelo.predict_proba(fila)[0, indice_positivo])

            return {"clase": clase, "score": score}

        return self.modelo.predict(X)

    def testear_modelo(self):
        """Calcula las métricas del clasificador entrenado sobre la partición de prueba."""
        X_train, X_test, y_train, y_test = self.particionar_datos()
        y_hat = self.modelo.predict(X_test)
        y_prob = self.modelo.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_hat, labels=[0, 1]).ravel()

        return {
            "accuracy": float(accuracy_score(y_test, y_hat)),
            "precision": float(precision_score(y_test, y_hat, zero_division=0)),
            "recall": float(recall_score(y_test, y_hat, zero_division=0)),
            "specificity": float(tn / (tn + fp)) if tn + fp else None,
            "f1": float(f1_score(y_test, y_hat, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob))
        }


    def probabilidades(self, X):
        """Devuelve la probabilidad de la clase positiva para cada fila."""
        return self.modelo.predict_proba(X)[:, 1]
                        



