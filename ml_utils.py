import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FEATURE_LABELS = [
    "age", "calorie_need", "sodium_caution", "protein_pref", "carb_pref",
    "vegetable_pref", "meat_pref", "seafood_pref", "spicy_pref", "sweet_pref",
    "breakfast_habit", "cooking_time", "food_budget", "exercise_freq",
    "water_habit", "snack_freq", "dairy_pref", "wholegrain_pref",
    "meal_regularity", "eating_out_freq"
]
LABEL_KR = {
    "age":"연령", "calorie_need":"열량 인식", "sodium_caution":"나트륨 주의",
    "protein_pref":"단백질 선호", "carb_pref":"탄수화물 선호",
    "vegetable_pref":"채소 선호", "meat_pref":"육류 선호", "seafood_pref":"해산물 선호",
    "spicy_pref":"매운맛 선호", "sweet_pref":"단맛 선호", "breakfast_habit":"아침 식사 습관",
    "cooking_time":"요리 시간 여유", "food_budget":"식비 여유", "exercise_freq":"운동 빈도",
    "water_habit":"물 섭취 습관", "snack_freq":"간식 빈도", "dairy_pref":"유제품 선호",
    "wholegrain_pref":"통곡물 선호", "meal_regularity":"식사 규칙성", "eating_out_freq":"외식 빈도"
}
# 8개 잠재 사용자 유형의 특성 평균(각 특성 0~10, 연령·열량은 별도 범위)
CENTERS = np.array([
 [24,2050,4,8,6,4,7,6,6,4,7,5,5,8,6,5,5,6,7,5],
 [31,1900,7,6,5,9,3,4,3,5,8,6,5,5,8,3,4,9,8,3],
 [27,2200,3,9,7,4,9,7,8,5,5,5,7,9,7,7,6,5,5,7],
 [42,1800,8,5,4,7,4,5,2,3,8,7,6,4,8,2,3,9,9,2],
 [23,2000,4,5,8,5,5,5,8,8,4,3,4,4,4,9,7,3,4,9],
 [36,2300,3,8,6,6,8,8,6,4,7,8,8,9,7,4,6,7,7,4],
 [52,1700,9,5,4,8,3,4,2,3,9,7,6,3,9,2,4,9,9,2],
 [29,1950,5,6,6,6,5,5,5,6,6,3,3,5,5,8,7,5,5,8]
], dtype=float)

def _generate(n_samples=60000, random_state=42):
    rng = np.random.default_rng(random_state)
    per = n_samples // 8
    rows = []
    for i, center in enumerate(CENTERS):
        n = per if i < 7 else n_samples - per * 7
        vals = rng.normal(center, [5,180,1.5,1.8,1.8,1.8,1.8,1.8,2,2,2,2,2,2,2,2,2,2,1.8,2], size=(n,20))
        vals[:,0] = np.clip(vals[:,0],18,75)
        vals[:,1] = np.clip(vals[:,1],1200,3000)
        vals[:,2:] = np.clip(vals[:,2:],0,10)
        rows.append(vals)
    arr = np.vstack(rows)
    rng.shuffle(arr)
    return pd.DataFrame(arr, columns=FEATURE_LABELS).round(2)

def build_model(n_samples=60000, n_clusters=8, random_state=42):
    data = _generate(n_samples, random_state)
    scaler = StandardScaler()
    X = scaler.fit_transform(data[FEATURE_LABELS])
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X)
    centers = scaler.inverse_transform(model.cluster_centers_)
    pca = PCA(n_components=2, random_state=random_state)
    pca_xy = pca.fit_transform(X)
    return {"data":data, "scaler":scaler, "model":model, "labels":labels,
            "centers":centers, "pca_xy":pca_xy, "pca_var":pca.explained_variance_ratio_}

def make_user_vector(p):
    # UI에서 입력받지 않은 특성은 중간값(5) 등 보수적인 기본값으로 설정
    vals = [
      p["age"], p["calorie_need"], p["sodium_caution"],
      p["protein_pref"], p["carb_pref"], p["vegetable_pref"], p["meat_pref"],
      p["seafood_pref"], p["spicy_pref"], p["sweet_pref"], p["breakfast_habit"],
      p["cooking_time"], p["food_budget"], p["exercise_freq"], p["water_habit"],
      p["snack_freq"], p["dairy_pref"], p["wholegrain_pref"], p["meal_regularity"],
      p["eating_out_freq"]
    ]
    return np.array(vals, dtype=float).reshape(1,-1)

def cluster_name(center):
    # 중심값의 특징을 바탕으로 이해하기 쉬운 설명형 이름 부여
    if center[5] >= 7 and center[6] <= 4:
        return "채소 중심 선호형"
    if center[3] >= 7 and center[6] >= 7:
        return "단백질·육류 선호형"
    if center[14] >= 7 and center[18] >= 8:
        return "규칙적 식생활형"
    if center[15] >= 7 or center[19] >= 7:
        return "간식·외식 빈도형"
    if center[12] >= 7 and center[13] >= 7:
        return "활동량·식비 여유형"
    if center[2] >= 7:
        return "영양 주의 관심형"
    if center[10] >= 7:
        return "아침 식사 습관형"
    return "균형·다양성 추구형"

def summarize_clusters(data, labels):
    d = data.copy()
    d["군집"] = labels + 1
    rows=[]
    for cid, g in d.groupby("군집"):
        means=g[FEATURE_LABELS].mean()
        top=means[["protein_pref","vegetable_pref","meat_pref","seafood_pref","wholegrain_pref"]].sort_values(ascending=False)
        rows.append({"군집":f"Cluster {cid}", "인원":f"{len(g):,}",
                     "평균 연령":round(means["age"],1),
                     "주요 특성":", ".join(LABEL_KR[k] for k in top.index[:2]),
                     "평균 식사 규칙성":round(means["meal_regularity"],1)})
    return pd.DataFrame(rows)

def recommend_score(menu, profile, preference, cluster_center=None):
    tags=menu["tags"]
    score = 0.0
    # 개인 입력과 소속 군집의 평균 선호를 함께 반영(개인 70%, 군집 30%)
    veg_pref = profile["vegetable_pref"]
    protein_pref = profile["protein_pref"]
    if cluster_center is not None:
        veg_pref = 0.7 * veg_pref + 0.3 * cluster_center[5]
        protein_pref = 0.7 * protein_pref + 0.3 * cluster_center[3]
    score += abs(tags["vegetable"] - veg_pref/10) * 1.0
    score += abs(tags["protein"] - protein_pref/10) * 0.8
    score += abs(tags["light"] - profile["light_pref"]/10) * 0.8
    score += abs(tags["quick"] - profile["quick_pref"]/10) * 0.8
    if preference == "가벼운 메뉴":
        score += menu["kcal"]/1000
    elif preference == "간단한 메뉴":
        score += 1-tags["quick"]
    return score
