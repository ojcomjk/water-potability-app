import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import streamlit as st

# 페이지 기본 설정
st.set_page_config(
    page_title="이 물은 먹을 수 있는 물일까?",
    page_icon="💧",
    layout="wide",
)

# 한글 폰트 깨짐 방지 (그래프용 영문 라벨 사용)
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

FEATURE_INFO = {
    "ph": ("pH (산성도)", 0.0, 14.0, 7.0, 0.1, "WHO 권장: 6.5 ~ 8.5"),
    "Hardness": ("Hardness (경도, mg/L)", 50.0, 350.0, 195.0, 1.0, "물 속 칼슘/마그네슘 양"),
    "Solids": ("Solids (총용존고형물, ppm)", 1000.0, 50000.0, 18000.0, 100.0, "물에 녹아있는 미네랄/염분"),
    "Chloramines": ("Chloramines (클로라민, ppm)", 0.0, 15.0, 7.0, 0.1, "소독제 성분"),
    "Sulfate": ("Sulfate (황산염, mg/L)", 100.0, 500.0, 330.0, 1.0, "자연적으로 포함된 황산염"),
    "Conductivity": ("Conductivity (전기전도도, μS/cm)", 150.0, 750.0, 400.0, 5.0, "이온 농도에 따른 전류 전도"),
    "Organic_carbon": ("Organic_carbon (유기탄소, ppm)", 2.0, 30.0, 12.0, 0.5, "유기물 오염 정도"),
    "Trihalomethanes": ("Trihalomethanes (트리할로메탄, μg/L)", 0.0, 130.0, 60.0, 1.0, "염소 소독 부산물"),
    "Turbidity": ("Turbidity (탁도, NTU)", 1.0, 7.0, 3.0, 0.1, "물의 흐림 정도 (낮을수록 맑음)"),
}

DATA_PATH = "water_potability.csv"
MODEL_PATH = "water_model.pkl"
SCALER_PATH = "scaler.pkl"


@st.cache_resource
def load_or_train_model():
    """저장된 모델이 있으면 불러오고, 없으면 바로 학습해서 반환"""
    df = pd.read_csv(DATA_PATH)
    for col in FEATURES:
        df[col] = df[col].fillna(df[col].mean())

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    else:
        X = df[FEATURES]
        y = df["Potability"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = RandomForestClassifier(
            n_estimators=100, max_depth=8, random_state=42
        )
        model.fit(X_scaled, y)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)

    return model, scaler, df


model, scaler, df = load_or_train_model()

# --- 메인 제목 ---
st.title("💧 이 물은 먹을 수 있는 물일까?")
st.markdown(
    "물의 **9가지 화학 성분**을 분석하여 **마실 수 있는 물(1)**인지 "
    "**마실 수 없는 물(0)**인지 예측하는 기계학습 웹 앱입니다."
)

# --- 왼쪽 사이드바 (사용자 입력) ---
st.sidebar.header("🔬 수질 성분 조절하기")
st.sidebar.write("슬라이더를 움직이면 결과가 바로 바뀝니다!")

# 빠른 테스트용 프리셋 버튼
preset = st.sidebar.radio(
    "빠른 샘플 선택",
    ["직접 조절", "깨끗한 물 예시", "오염된 물 예시"],
    index=0,
)

if preset == "깨끗한 물 예시":
    defaults = {
        "ph": 7.1,
        "Hardness": 185.0,
        "Solids": 16000.0,
        "Chloramines": 6.8,
        "Sulfate": 325.0,
        "Conductivity": 380.0,
        "Organic_carbon": 10.5,
        "Trihalomethanes": 52.0,
        "Turbidity": 2.6,
    }
elif preset == "오염된 물 예시":
    defaults = {
        "ph": 10.2,
        "Hardness": 250.0,
        "Solids": 32000.0,
        "Chloramines": 9.8,
        "Sulfate": 410.0,
        "Conductivity": 570.0,
        "Organic_carbon": 18.5,
        "Trihalomethanes": 95.0,
        "Turbidity": 4.8,
    }
else:
    defaults = {col: FEATURE_INFO[col][3] for col in FEATURES}

user_inputs = {}
for col in FEATURES:
    label, min_val, max_val, _, step, help_text = FEATURE_INFO[col]
    user_inputs[col] = st.sidebar.slider(
        label,
        min_value=float(min_val),
        max_value=float(max_val),
        value=float(defaults[col]),
        step=float(step),
        help=help_text,
    )

# --- 예측 수행 ---
input_df = pd.DataFrame([user_inputs])
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)[0]
probabilities = model.predict_proba(input_scaled)[0]

prob_unsafe = probabilities[0] * 100
prob_safe = probabilities[1] * 100

# --- 결과 화면 ---
st.divider()
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("📊 AI 판정 결과")
    if prediction == 1:
        st.success("### ✅ 마실 수 있는 물입니다! (클래스: 1)")
        st.metric("음용 가능 확률", f"{prob_safe:.1f}%")
        st.progress(prob_safe / 100)
    else:
        st.error("### ⛔ 마실 수 없는 물입니다! (클래스: 0)")
        st.metric("음용 불가능 확률", f"{prob_unsafe:.1f}%")
        st.progress(prob_unsafe / 100)

    st.caption(
        "※ 이 결과는 교육용 기계학습 모델의 예측치이며, 실제 식수 판정에는 반드시 공식 수질 검사를 받아야 합니다."
    )

with col2:
    st.subheader("📈 어떤 성분이 중요할까요?")
    importances = model.feature_importances_
    imp_df = pd.DataFrame(
        {"Feature": FEATURES, "Importance": importances}
    ).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#2E86C1")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Random Forest Importance")
    plt.tight_layout()
    st.pyplot(fig)

# --- 하단 데이터 탐색 탭 ---
st.divider()
tab1, tab2 = st.tabs(["내가 입력한 값 확인", "학습 데이터 미리보기"])

with tab1:
    st.dataframe(input_df, use_container_width=True)

with tab2:
    st.write(f"전체 데이터 수: **{len(df)}개** (마실 수 있음: {int(df['Potability'].sum())}개 / 없음: {int((df['Potability']==0).sum())}개)")
    st.dataframe(df.head(15), use_container_width=True)
