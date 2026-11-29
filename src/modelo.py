from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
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
        X = self.data[self.numericas + self.categoricas]
        y = self.data["diabetes"]

        return train_test_split(
            X, y,
            test_size=0.30,
            stratify=y,
            random_state=self.random_state,
        )

    def entrenar_modelo(self):
        X_train, X_test, y_train, y_test = self.particionar_datos()
        self.modelo.fit(X_train, y_train)
        return self

    def predecir(self, X):
        if isinstance(X, dict):
            fila = pd.DataFrame([X], columns=self.variables)
            clase = int(self.modelo.predict(fila)[0])
            indice_positivo = list(self.modelo.classes_).index(1)
            score = float(self.modelo.predict_proba(fila)[0, indice_positivo])

            return {"clase": clase, "score": score}

        return self.modelo.predict(X)

    def probabilidades(self, X):
        return self.modelo.predict_proba(X)[:, 1]
                        



