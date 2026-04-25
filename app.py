import streamlit as st
import pandas as pd
import re

# --- 数据加载与预处理 ---
@st.cache_data
def load_data():
    df = pd.read_csv("merged_electronics_dataset.csv")
    
    def extract_rating(text):
        if pd.isna(text):
            return None
        match = re.search(r'(\d+\.?\d*)', str(text))
        return float(match.group(1)) if match else None
    df['rating_num'] = df['review_rating'].apply(extract_rating)
    
    def clean_price(price_str):
        if pd.isna(price_str):
            return None
        cleaned = str(price_str).replace('₹', '').replace(',', '')
        return float(cleaned) if cleaned else None
    df['actual_price_num'] = df['actual_price'].apply(clean_price)
    
    def sentiment(rating):
        if pd.isna(rating):
            return '未知'
        elif rating >= 4:
            return '好评'
        elif rating == 3:
            return '中评'
        else:
            return '差评'
    df['sentiment'] = df['rating_num'].apply(sentiment)
    
    df['brand'] = df['name'].str.split().str[0]
    return df

df = load_data()

# --- 页面配置 ---
st.set_page_config(page_title="AI选品分析Demo", layout="wide")
st.title("🚀 跨境电商AI选品洞察看板")
st.caption("数据来源：Amazon印度站消费电子评论 | 用于AI产品经理作品集展示")

# --- 侧边栏 ---
st.sidebar.header("🔍 数据筛选")
selected_brands = st.sidebar.multiselect(
    "选择品牌（可多选）",
    options=sorted(df['brand'].unique()),
    default=[]
)

if selected_brands:
    filtered_df = df[df['brand'].isin(selected_brands)]
else:
    filtered_df = df

st.sidebar.metric("📊 当前展示评论数", len(filtered_df))
st.sidebar.metric("⭐ 平均评分", round(filtered_df['rating_num'].mean(), 2))
st.sidebar.metric("😞 差评数量", len(filtered_df[filtered_df['sentiment'] == '差评']))

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI 分析总结")
st.sidebar.markdown("""
- **电池/续航**是用户最大痛点（13.3%）
- **中端价格段**差评率反而最高（8.57%）
- **Dyazo品牌**风险最高（差评率19%）
""")

# --- 主区域：Tab ---
tab1, tab2, tab3, tab4 = st.tabs(["📈 核心数据概览", "🔍 差评深度分析", "⚠️ 品牌风险评估", "💰 价格段分析"])

with tab1:
    st.header("整体评价分布")
    sentiment_counts = filtered_df['sentiment'].value_counts()
    col1, col2, col3 = st.columns(3)
    col1.metric("👍 好评数", sentiment_counts.get('好评', 0))
    col2.metric("😐 中评数", sentiment_counts.get('中评', 0))
    col3.metric("👎 差评数", sentiment_counts.get('差评', 0))
    
    st.header("评分分布直方图")
    st.bar_chart(filtered_df['rating_num'].value_counts().sort_index())

with tab2:
    st.header("差评问题聚类（静态演示）")
    st.caption("以下为基于全量数据预分析的结果，代表核心痛点")
    
    issue_data = {
        '问题类别': ['电池/续航', '卡顿/性能', '屏幕/显示', '售后/服务', '相机/拍照', 
                  '声音/音质', '发热', '做工/质感', '连接/信号', '假货/仿品', '软件/系统', '其他'],
        '提及次数': [54, 35, 31, 30, 22, 19, 14, 13, 5, 4, 2, 177],
        '占比(%)': [13.3, 8.6, 7.6, 7.4, 5.4, 4.7, 3.4, 3.2, 1.2, 1.0, 0.5, 43.6]
    }
    issue_df = pd.DataFrame(issue_data)
    
    st.subheader("Top 5 差评问题")
    st.bar_chart(issue_df.set_index('问题类别')['提及次数'].head(5))
    
    st.subheader("详细问题列表")
    st.dataframe(issue_df, use_container_width=True)

with tab3:
    st.header("品牌差评率排行")
    st.caption("仅展示评论数≥20的品牌，差评率高于15%标红")
    
    brand_stats = filtered_df.groupby('brand').agg(
        总评论数=('rating_num', 'count'),
        平均评分=('rating_num', 'mean'),
        差评数=('sentiment', lambda x: (x == '差评').sum())
    )
    brand_stats['差评率%'] = (brand_stats['差评数'] / brand_stats['总评论数'] * 100).round(1)
    brand_risk = brand_stats[brand_stats['总评论数'] >= 20].sort_values('差评率%', ascending=False)
    
    def highlight_high_risk(val):
        color = 'lightcoral' if val > 15 else ''
        return f'background-color: {color}'
    
    styled_df = brand_risk.style.map(highlight_high_risk, subset=['差评率%'])
    st.dataframe(styled_df, use_container_width=True)

with tab4:
    st.header("价格段与用户满意度")
    st.caption("按业务逻辑分段，分析不同价位的平均评分")
    
    # 价格分段
    df['price_segment_v2'] = pd.cut(
        df['actual_price_num'],
        bins=[0, 500, 1500, 3000, 5000, float('inf')],
        labels=['超低价(<₹500)', '低价(₹500-1500)', '中端(₹1500-3000)', '中高端(₹3000-5000)', '高端(>₹5000)']
    )
    
    price_stats = df.groupby('price_segment_v2', observed=True).agg(
        商品数量=('name', 'count'),
        平均评分=('rating_num', 'mean')
    ).round(2)
    
    st.dataframe(price_stats, use_container_width=True)
    
    st.subheader("核心洞察")
    st.markdown("""
    - **₹1500-5000 是“满意度洼地”**：中端/中高端产品的平均评分最低，用户期望与实际体验落差最大
    - **超低价走量可行**：<₹500 的产品评分较高（4.52），用户预期低容易超预期
    - **高端品牌溢价**：>₹5000 评分回升至 4.51，品牌力开始起作用
    """)

st.markdown("---")
st.markdown("👨‍💻 该Demo为AI产品经理求职作品集的一部分，展示数据洞察与产品化能力。")