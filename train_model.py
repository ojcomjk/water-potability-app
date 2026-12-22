import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. 데이터 불러오기
DATA_PATH = "water_potability.csv"
MODEL_PATH = "water_model.pkl"
SCALER_PATH = "scaler.pkl"
FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


def train_and_save():
    print("1. 수질 데이터를 불러오는 중...")
    df = pd.read_csv(DATA_PATH)

    # 결측치(빈칸)를 각 열의 평균값으로 채우기
    print("2. 결측치 전처리 중 (평균값으로 대체)...")
    for col in FEATURES:
        df[col] = df[col].fillna(df[col].mean())

    X = df[FEATURES]
    y = df["Potability"]

    # 학습용 데이터(80%)와 테스트용 데이터(20%) 분리
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 데이터 스케일링 (서로 다른 단위의 값을 비슷한 범위로 맞춤)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. 모델 학습 (랜덤 포레스트)
    print("3. 랜덤 포레스트 모델 학습 중...")
    model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # 4. 모델 평가
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n모델 테스트 정확도: {acc * 100:.2f}%")
    print("\n[분류 리포트]")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["마실 수 없음(0)", "마실 수 있음(1)"],
            zero_division=0,
        )
    )
    print("[혼동 행렬 (Confusion Matrix)]")
    print(confusion_matrix(y_test, y_pred))

    # 5. 모델 및 스케일러 저장
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(
        f"\n완료! 모델이 '{MODEL_PATH}'와 '{SCALER_PATH}'로 저장되었습니다."
    )


if __name__ == "__main__":
    train_and_save()
