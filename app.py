import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from ml_utils import (
    FEATURE_LABELS, build_model, make_user_vector, cluster_name,
    summarize_clusters, recommend_score
)

st.set_page_config(page_title="AI 맞춤형 식단 추천 시스템", page_icon="🥗", layout="wide")

MENU_DB = [
    {"name":"오트밀 바나나 볼","meal":"아침","diet":["채식","비건"],"ingredients":["귀리","바나나","두유"],"allergens":["대두"],"kcal":320,"sodium":120,"reason":"귀리와 과일을 활용한 간단한 아침 메뉴.","tags":{"vegetable":0.4,"protein":0.3,"light":0.9,"quick":0.9}},
    {"name":"두부 채소 덮밥","meal":"점심","diet":["채식","비건"],"ingredients":["두부","현미밥","브로콜리","당근"],"allergens":["대두"],"kcal":430,"sodium":380,"reason":"두부와 여러 채소를 함께 먹을 수 있는 메뉴.","tags":{"vegetable":0.9,"protein":0.7,"light":0.5,"quick":0.6}},
    {"name":"렌틸콩 샐러드","meal":"점심","diet":["채식","비건"],"ingredients":["렌틸콩","양상추","토마토","오이"],"allergens":[],"kcal":350,"sodium":190,"reason":"콩류와 채소를 조합한 메뉴.","tags":{"vegetable":1.0,"protein":0.6,"light":0.9,"quick":0.8}},
    {"name":"버섯 현미 리조또","meal":"저녁","diet":["채식"],"ingredients":["현미","버섯","우유","치즈"],"allergens":["우유"],"kcal":480,"sodium":510,"reason":"버섯과 곡물을 활용한 따뜻한 메뉴.","tags":{"vegetable":0.5,"protein":0.4,"light":0.3,"quick":0.3}},
    {"name":"닭가슴살 채소 도시락","meal":"점심","diet":["일반"],"ingredients":["닭고기","현미밥","브로콜리","당근"],"allergens":[],"kcal":450,"sodium":320,"reason":"닭고기와 채소를 함께 구성한 메뉴.","tags":{"vegetable":0.6,"protein":1.0,"light":0.6,"quick":0.8}},
    {"name":"연어구이와 채소","meal":"저녁","diet":["일반"],"ingredients":["연어","고구마","아스파라거스"],"allergens":["생선"],"kcal":520,"sodium":280,"reason":"생선과 채소, 고구마를 함께 구성한 메뉴.","tags":{"vegetable":0.7,"protein":0.9,"light":0.4,"quick":0.4}},
    {"name":"달걀 채소 샌드위치","meal":"아침","diet":["일반","채식"],"ingredients":["달걀","통밀빵","양상추","토마토"],"allergens":["달걀","밀"],"kcal":390,"sodium":470,"reason":"간단하게 준비할 수 있는 아침 메뉴.","tags":{"vegetable":0.4,"protein":0.6,"light":0.5,"quick":1.0}},
    {"name":"콩고기 토마토 파스타","meal":"저녁","diet":["채식","비건"],"ingredients":["콩고기","토마토","파스타면"],"allergens":["대두","밀"],"kcal":460,"sodium":420,"reason":"식물성 재료로 만든 파스타 메뉴.","tags":{"vegetable":0.5,"protein":0.7,"light":0.3,"quick":0.5}},
    {"name":"그릭요거트 과일 컵","meal":"아침","diet":["채식"],"ingredients":["요거트","딸기","블루베리","견과류"],"allergens":["우유","견과류"],"kcal":290,"sodium":90,"reason":"요거트와 과일, 견과류를 조합한 메뉴.","tags":{"vegetable":0.3,"protein":0.4,"light":1.0,"quick":1.0}},
    {"name":"현미밥 두부 된장국","meal":"저녁","diet":["채식"],"ingredients":["현미밥","두부","된장","애호박"],"allergens":["대두"],"kcal":410,"sodium":620,"reason":"밥과 두부, 채소를 곁들인 한식 메뉴.","tags":{"vegetable":0.6,"protein":0.6,"light":0.5,"quick":0.4}},
    {"name":"닭고기 채소죽","meal":"아침","diet":["일반"],"ingredients":["쌀","닭고기","당근","애호박"],"allergens":[],"kcal":310,"sodium":260,"reason":"부드럽게 먹을 수 있는 죽 메뉴.","tags":{"vegetable":0.3,"protein":0.6,"light":0.9,"quick":0.7}},
    {"name":"참치 채소 비빔밥","meal":"점심","diet":["일반"],"ingredients":["참치","현미밥","오이","당근","상추"],"allergens":["생선"],"kcal":440,"sodium":490,"reason":"생선과 여러 채소를 한 그릇에 담은 메뉴.","tags":{"vegetable":0.6,"protein":0.9,"light":0.5,"quick":0.6}},
]
ALLERGIES = ["우유", "달걀", "대두", "밀", "생선", "견과류"]
CONDITIONS = ["당뇨 식단 주의", "고혈압 식단 주의", "유당불내증"]

st.title("🥗 AI 기반 개인 맞춤형 식단 추천 시스템")
st.caption("캡스톤디자인 · 머신러닝 확장 버전")
st.info("본 프로그램은 교육용 시연 시스템입니다. 군집화는 유사한 식생활 특성을 탐색하며, 의료·영양 진단이나 처방을 대신하지 않습니다.")

@st.cache_resource(show_spinner="60,000개 가상 사용자 데이터로 K-Means 모델을 학습하고 있어요...")
def load_model():
    return build_model(n_samples=60000, n_clusters=8, random_state=42)

model_bundle = load_model()
model = model_bundle["model"]
scaler = model_bundle["scaler"]
data = model_bundle["data"]
labels = model_bundle["labels"]
centers = model_bundle["centers"]
pca_xy = model_bundle["pca_xy"]
pca_var = model_bundle["pca_var"]

st.subheader("1. 나의 식단 정보 입력")
with st.form("profile"):
    c1, c2, c3 = st.columns(3)
    with c1:
        diet = st.selectbox("식단 유형", ["일반식", "채식", "비건"])
        meal_choice = st.selectbox("추천할 끼니", ["하루 3끼", "아침", "점심", "저녁"])
        age_band = st.selectbox("연령대", ["20대", "30대", "40대", "50대 이상"], index=0)
    with c2:
        preference = st.selectbox("식단 선호", ["균형 잡힌 식사", "간단한 메뉴", "가벼운 메뉴"])
        allergies = st.multiselect("알레르기 또는 피하고 싶은 식품", ALLERGIES)
        conditions = st.multiselect("고려할 건강 관련 식단 조건", CONDITIONS)
    with c3:
        st.markdown("**식생활 특성 (군집 분석 입력값)**")
        veggie = st.slider("채소 선호도", 0, 10, 6)
        protein = st.slider("단백질 선호도", 0, 10, 6)
        meat = st.slider("육류 선호도", 0, 10, 5)
        seafood = st.slider("해산물 선호도", 0, 10, 5)
        light = st.slider("가벼운 식사 선호도", 0, 10, 5)
        quick = st.slider("간편식 선호도", 0, 10, 5)
    with st.expander("추가 식생활 특성 입력 (군집 분류 정확도 개선용)"):
        x1, x2, x3, x4 = st.columns(4)
        with x1:
            spicy = st.slider("매운맛 선호", 0, 10, 5)
            sweet = st.slider("단맛 선호", 0, 10, 5)
            breakfast = st.slider("아침 식사 빈도", 0, 10, 6)
            cooking = st.slider("요리 시간 여유", 0, 10, 5)
            budget = st.slider("식비 여유", 0, 10, 5)
        with x2:
            exercise = st.slider("운동 빈도", 0, 10, 4)
            water = st.slider("물 섭취 습관", 0, 10, 5)
            snacks = st.slider("간식 섭취 빈도", 0, 10, 5)
            dairy = st.slider("유제품 선호", 0, 10, 5)
            grains = st.slider("통곡물 선호", 0, 10, 6)
        with x3:
            regularity = st.slider("식사 규칙성", 0, 10, 6)
            eating_out = st.slider("외식 빈도", 0, 10, 5)
            calorie = st.slider("하루 필요 열량 인식", 1200, 3000, 2000, step=100)
            sodium = st.slider("나트륨 주의 수준", 0, 10, 5)
            age_num = st.slider("연령 특성", 20, 70, 25, step=5)
        with x4:
            carb = st.slider("탄수화물 선호", 0, 10, 5)
            fruit = st.slider("과일 선호", 0, 10, 6)
            homecook = st.slider("집밥 선호", 0, 10, 6)
            meal_count = st.slider("하루 식사 횟수 선호", 1, 5, 3)
            st.caption("위 특성값은 사용자가 직접 입력하는 선호·생활 습관이며, 의학적 측정값이 아닙니다.")
    submitted = st.form_submit_button("✨ 맞춤 식단 추천받기", use_container_width=True)

def acceptable(m):
    if diet == "채식" and "채식" not in m["diet"]:
        return False
    if diet == "비건" and "비건" not in m["diet"]:
        return False
    if set(allergies).intersection(m["allergens"]):
        return False
    if "유당불내증" in conditions and ("우유" in m["ingredients"] or "우유" in m["allergens"]):
        return False
    if "고혈압 식단 주의" in conditions and m["sodium"] > 500:
        return False
    return True

if submitted:
    age_map = {"20대":25, "30대":35, "40대":45, "50대 이상":58}
    profile = {
        "age": age_num if age_num != 25 else age_map[age_band],
        "calorie_need": calorie, "sodium_caution": sodium, "protein_pref": protein,
        "carb_pref": carb, "vegetable_pref": veggie, "meat_pref": meat,
        "seafood_pref": seafood, "spicy_pref": spicy, "sweet_pref": sweet,
        "breakfast_habit": breakfast, "cooking_time": cooking, "food_budget": budget,
        "exercise_freq": exercise, "water_habit": water, "snack_freq": snacks,
        "dairy_pref": dairy, "wholegrain_pref": grains, "meal_regularity": regularity,
        "eating_out_freq": eating_out, "light_pref": light, "quick_pref": quick,
        "fruit_pref": fruit, "homecook_pref": homecook, "meal_count_pref": meal_count
    }
    # 20개 모델 특성 중 주요 입력을 반영하고, 추가 선호값은 모델 특성에 매핑
    user_vector = make_user_vector(profile)
    cluster_id = int(model.predict(scaler.transform(user_vector))[0])
    cluster_title = cluster_name(centers[cluster_id])
    st.subheader("2. 나의 사용자 유형 분석")
    m1, m2 = st.columns(2)
    m1.metric("분류된 군집", f"Cluster {cluster_id + 1}")
    m2.metric("군집 유형", cluster_title)
    st.write("입력한 식생활 특성을 60,000개 가상 사용자 데이터의 군집과 비교해 가장 가까운 유형으로 분류했어요.")
    with st.expander("군집별 데이터 요약 보기"):
        st.dataframe(summarize_clusters(data, labels), use_container_width=True, hide_index=True)

    options = [m for m in MENU_DB if acceptable(m)]
    if meal_choice != "하루 3끼":
        options = [m for m in options if m["meal"] == meal_choice]
    options = sorted(options, key=lambda m: recommend_score(m, profile, preference, centers[cluster_id]))
    selected = []
    if meal_choice == "하루 3끼":
        for meal in ["아침", "점심", "저녁"]:
            candidates = [m for m in options if m["meal"] == meal]
            if candidates:
                selected.append(candidates[0])
    else:
        selected = options[:3]

    st.subheader("3. 맞춤 식단 추천 결과")
    if not selected:
        st.warning("선택한 조건에 맞는 메뉴가 없어요. 조건을 조금 조정해 주세요.")
    else:
        for m in selected:
            with st.container(border=True):
                st.markdown(f"### {m['meal']} · {m['name']}")
                st.write(m["reason"])
                st.write("**주요 재료:** " + ", ".join(m["ingredients"]))
                a, b = st.columns(2)
                a.metric("예시 열량", f"{m['kcal']} kcal")
                b.metric("예시 나트륨", f"{m['sodium']} mg")
                st.caption(f"추천 기준: 알레르기·식단 조건 필터링 + {cluster_title} 유형 및 개인 선호도")
    if "당뇨 식단 주의" in conditions:
        st.warning("당뇨 관련 조건이 선택됐어요. 현재 메뉴 데이터는 탄수화물·당류를 정밀 계산하지 않으므로 혈당 관리용 식단으로 사용하지 마세요.")
    if "고혈압 식단 주의" in conditions:
        st.caption("고혈압 조건은 예시 나트륨 수치가 500mg 초과인 메뉴를 제외하는 단순 규칙으로 반영했습니다.")
    if "유당불내증" in conditions:
        st.caption("유당불내증 조건은 메뉴 데이터에 표시된 우유 재료를 기준으로 제외합니다. 제품별 유당 함량과 교차오염은 확인하지 않습니다.")

st.subheader("4. K-Means 군집 분석 시각화")
fig, ax = plt.subplots(figsize=(9, 5))
scatter = ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=labels, s=4, alpha=0.35, cmap="tab10")
ax.set_xlabel(f"주성분 1 ({pca_var[0]*100:.1f}%)")
ax.set_ylabel(f"주성분 2 ({pca_var[1]*100:.1f}%)")
ax.set_title("PCA 2차원 사용자 군집 분포 (합성 데이터)")
ax.grid(alpha=0.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption("PCA는 20개 특성을 2차원으로 축소해 군집 분포를 시각화한 것입니다. 실제 사용자 데이터가 아닌 재현 가능한 합성 데이터 60,000건을 사용합니다.")

with st.expander("데이터 및 모델 정보"):
    st.write(f"- 데이터 규모: {len(data):,}행")
    st.write(f"- 분석 특성: {len(FEATURE_LABELS)}개")
    st.write("- 군집 수: 8개")
    st.write("- 알고리즘: K-Means (random_state=42)")
    st.write("- 시각화: PCA 2차원 축소")
    st.download_button("합성 사용자 데이터 CSV 다운로드", data=data.to_csv(index=False).encode("utf-8-sig"),
                       file_name="synthetic_meal_users_60000.csv", mime="text/csv")

st.divider()
st.caption("※ 메뉴·영양 수치는 예시값입니다. 합성 데이터는 학습·시연 목적으로 생성했으며 실제 인구집단을 대표하지 않습니다. 알레르기 제품 라벨과 교차오염 가능성을 별도로 확인해야 합니다.")
