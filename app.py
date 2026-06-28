import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent / "videos.csv"

st.set_page_config(page_title="Video Search Mini Agent", page_icon="🔎", layout="wide")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["content_text"] = df["title"] + " " + df["description"] + " " + df["tags"]
    return df


def parse_query(query: str) -> dict:
    """A small rule-based query parser.

    This is not meant to replace a real intent model. It is only used to show
    how query understanding can be connected with retrieval and ranking.
    """
    q = query.lower()

    intent = "general"
    if any(word in query for word in ["教程", "入门", "学习", "复习", "考试", "怎么", "如何"]):
        intent = "learning"
    if any(word in query for word in ["实习", "简历", "面试", "求职", "投递"]):
        intent = "career"
    if any(word in query for word in ["算法", "搜索", "推荐", "模型", "Agent", "agent", "LLM", "AI", "ai"]):
        intent = "tech"

    difficulty = "unknown"
    if any(word in query for word in ["零基础", "入门", "简单", "基础"]):
        difficulty = "beginner"
    elif any(word in query for word in ["进阶", "深入", "高级"]):
        difficulty = "advanced"

    preferred_length = "any"
    if any(word in query for word in ["短", "快速", "几分钟", "10分钟", "十分钟"]):
        preferred_length = "short"
    elif any(word in query for word in ["详细", "完整", "系统"]):
        preferred_length = "long"

    topic_candidates = [
        "Python", "AI", "Agent", "LLM", "搜索", "推荐", "算法", "统计学", "金融数学",
        "Streamlit", "Pandas", "TF-IDF", "余弦相似度", "简历", "实习"
    ]
    topics = [t for t in topic_candidates if t.lower() in q or t in query]

    return {
        "intent": intent,
        "difficulty": difficulty,
        "preferred_length": preferred_length,
        "topics": topics or ["未识别出明确主题"]
    }


def semantic_recall(query: str, df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    corpus = df["content_text"].tolist()
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    vectors = vectorizer.fit_transform(corpus + [query])
    query_vec = vectors[-1]
    video_vecs = vectors[:-1]
    scores = cosine_similarity(query_vec, video_vecs).flatten()

    recalled = df.copy()
    recalled["relevance_score"] = scores
    return recalled.sort_values("relevance_score", ascending=False).head(top_k).copy()


def normalize_popularity(series: pd.Series) -> pd.Series:
    min_v = series.min()
    max_v = series.max()
    if max_v == min_v:
        return pd.Series([0.5] * len(series), index=series.index)
    return (series - min_v) / (max_v - min_v)


def get_duration_score(duration: float, preference: str) -> float:
    if preference == "短视频优先":
        if duration <= 8:
            return 1.0
        if duration <= 12:
            return 0.7
        return 0.35
    if preference == "长内容优先":
        if duration >= 15:
            return 1.0
        if duration >= 10:
            return 0.65
        return 0.35
    return 0.6


def get_preference_score(row: pd.Series, interests: list[str], preferred_category: str) -> float:
    score = 0.0
    text = f"{row['title']} {row['description']} {row['tags']}"
    for interest in interests:
        if interest and interest in text:
            score += 0.22

    category_map = {
        "学习/课程": "education",
        "求职/实习": "career",
        "技术/算法": "tech",
        "都可以": "any"
    }
    target_category = category_map.get(preferred_category, "any")
    if target_category != "any" and row["category"] == target_category:
        score += 0.34

    return min(score, 1.0)


def explain_result(row: pd.Series) -> str:
    reasons = []
    if row["relevance_score"] >= 0.20:
        reasons.append("和搜索词文本相似度较高")
    if row["preference_score"] >= 0.35:
        reasons.append("匹配用户兴趣或偏好类别")
    if row["duration_score"] >= 0.70:
        reasons.append("视频时长符合偏好")
    if row["popularity_score"] >= 0.65:
        reasons.append("内容热度较高")
    if not reasons:
        reasons.append("在召回结果中综合得分相对靠前")
    return "；".join(reasons)


def rank_videos(recalled: pd.DataFrame, interests: list[str], preferred_category: str, duration_preference: str) -> pd.DataFrame:
    ranked = recalled.copy()
    ranked["popularity_score"] = normalize_popularity(ranked["popularity"])
    ranked["duration_score"] = ranked["duration_min"].apply(lambda x: get_duration_score(x, duration_preference))
    ranked["preference_score"] = ranked.apply(
        lambda row: get_preference_score(row, interests, preferred_category), axis=1
    )

    ranked["final_score"] = (
        0.55 * ranked["relevance_score"] +
        0.25 * ranked["preference_score"] +
        0.15 * ranked["popularity_score"] +
        0.05 * ranked["duration_score"]
    )
    ranked["reason"] = ranked.apply(explain_result, axis=1)
    return ranked.sort_values("final_score", ascending=False).reset_index(drop=True)


st.title("🔎 Video Search Mini Agent")
st.caption("一个用于展示 Query 意图理解、语义召回和个性化排序的小型 Demo")

with st.sidebar:
    st.header("用户偏好设置")
    interests = st.multiselect(
        "最近感兴趣的内容",
        ["Python", "AI", "Agent", "搜索", "推荐", "算法", "统计学", "金融数学", "简历", "实习", "Streamlit"],
        default=["Python", "AI", "实习"]
    )
    preferred_category = st.selectbox("偏好内容类型", ["都可以", "学习/课程", "求职/实习", "技术/算法"], index=1)
    duration_preference = st.radio("时长偏好", ["不限制", "短视频优先", "长内容优先"], index=1)
    top_k = st.slider("召回数量", 5, 15, 10)

query = st.text_input("输入搜索词", value="适合零基础的 Python 入门教程")

if query:
    df = load_data()
    parsed = parse_query(query)
    recalled = semantic_recall(query, df, top_k=top_k)
    ranked = rank_videos(recalled, interests, preferred_category, duration_preference)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Query 意图解析")
        st.json(parsed)
        st.info(
            "这个 Demo 使用规则解析 Query，用 TF-IDF 做语义召回，再把相关性、用户偏好、热度和时长合成最终排序分数。"
        )

    with col2:
        st.subheader("排序结果")
        for idx, row in ranked.iterrows():
            with st.container(border=True):
                st.markdown(f"### {idx + 1}. {row['title']}")
                st.write(row["description"])
                st.write(f"**标签：** {row['tags']}  |  **时长：** {row['duration_min']} 分钟  |  **热度：** {row['popularity']}")
                st.write(f"**推荐理由：** {row['reason']}")
                st.progress(float(min(row["final_score"], 1.0)))
                st.caption(
                    f"final={row['final_score']:.3f} | relevance={row['relevance_score']:.3f} | "
                    f"preference={row['preference_score']:.3f} | popularity={row['popularity_score']:.3f} | "
                    f"duration={row['duration_score']:.3f}"
                )

    st.subheader("当前排序表")
    show_cols = [
        "video_id", "title", "category", "duration_min", "popularity",
        "relevance_score", "preference_score", "popularity_score", "duration_score", "final_score"
    ]
    st.dataframe(ranked[show_cols], use_container_width=True)
