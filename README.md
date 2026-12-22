# 💧 이 물은 먹을 수 있는 물일까? (Water Potability Classifier)

9가지 수질 화학 성분을 입력받아 **마실 수 있는 물(1)**인지 **마실 수 없는 물(0)**인지 분류하는 기계학습(Random Forest) 기반 Streamlit 웹 앱입니다.

## 📁 파일 구성
| 파일명 | 기능 |
| :--- | :--- |
| `app.py` | Streamlit 웹 앱 실행 파일 |
| `train_model.py` | 기계학습 모델 학습 및 평가 (정확도, 혼동 행렬 출력 및 모델 저장) |
| `requirements.txt` | 실행에 필요한 파이썬 라이브러리 목록 |
| `water_potability.csv` | 수질 데이터셋 (9개 특성 + Potability 정답 라벨) |
| `README.md` | 프로젝트 소개 및 배포 가이드 |

---

## 💻 내 컴퓨터(로컬)에서 실행하기

1. **필요한 라이브러리 설치**
   ```bash
   pip install -r requirements.txt
   ```

2. **기계학습 모델 학습 및 평가**
   ```bash
   python train_model.py
   ```
   실행하면 콘솔에 정확도와 혼동 행렬이 출력되고, `water_model.pkl`과 `scaler.pkl` 파일이 생성됩니다.

3. **Streamlit 웹 앱 실행**
   ```bash
   streamlit run app.py
   ```

---

## 🚀 GitHub 업로드 및 Streamlit Community Cloud 배포 방법

1. **GitHub 저장소(Repository) 만들기**
   - GitHub에 로그인 후 우측 상단 `+` → `New repository` 클릭
   - 저장소 이름(예: `water-potability-app`)을 입력하고 `Public` 선택 후 생성
   - `Add file` → `Upload files`를 눌러 프로젝트의 5개 파일을 모두 업로드하고 `Commit changes` 클릭

2. **Streamlit Community Cloud에 배포하기**
   - [Streamlit Community Cloud](https://share.streamlit.io/)에 접속하여 GitHub 계정으로 로그인
   - 우측 상단 `New app` 버튼 클릭
   - 방금 만든 저장소(`water-potability-app`), 브랜치(`main`), 실행 파일(`app.py`) 선택
   - `Deploy!` 버튼을 클릭하면 1~2분 뒤 나만의 웹 서비스 주소(`https://...streamlit.app`)가 완성됩니다!
