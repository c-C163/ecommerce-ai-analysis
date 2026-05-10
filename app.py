import streamlit as st
import pandas as pd
import re
from openai import OpenAI

# ==========================================
# 1. 自定义 CSS（和 HTML 官网统一视觉风格）
# ==========================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
    .stApp {
        background-color: #faf9f7;
        font-family: 'Inter', system-ui, sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Noto Serif SC', serif !important;
        color: #2d2a26 !important;
        font-weight: 700 !important;
    }
    p, li, span, div, label {
        color: #4a453d;
    }
    [data-testid="stSidebar"] {
        background-color: #f5f3ef;
        border-right: 1px solid #e8e4dc;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {
        color: #4a453d !important;
    }
    .stButton > button {
        background-color: #2d2a26;
        color: #faf9f7;
        border-radius: 9999px;
        border: none;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        letter-spacing: 0.05em;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #4a453d;
        transform: translateY(-1px);
    }
    [data-testid="stMetric"] {
        background-color: white;
        border-radius: 1rem;
        padding: 1.25rem;
        border: 1px solid #e8e4dc;
        box-shadow: 0 4px 6px -1px rgba(45, 42, 38, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #8a8275 !important;
        font-size: 0.875rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #2d2a26 !important;
        font-family: 'Noto Serif SC', serif !important;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0;
        border-bottom: 1px solid #e8e4dc;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8a8275;
        font-size: 0.875rem;
        letter-spacing: 0.05em;
        padding: 1rem 1.5rem;
        border-bottom: 2px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #2d2a26 !important;
        font-weight: 600;
        border-bottom: 2px solid #2d2a26 !important;
    }
    .stDataFrame {
        border-radius: 1rem;
        overflow: hidden;
        border: 1px solid #e8e4dc;
    }
    a {
        color: #a08060 !important;
        text-decoration: none !important;
    }
    a:hover {
        color: #c4a882 !important;
    }
    hr {
        border-color: #e8e4dc !important;
    }
    .back-to-site {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background-color: white;
        border: 1px solid #e8e4dc;
        color: #4a453d;
        padding: 0.75rem 1.5rem;
        border-radius: 9999px;
        font-size: 0.875rem;
        font-weight: 500;
        transition: all 0.3s ease;
        text-decoration: none;
        width: 100%;
        justify-content: center;
        margin-bottom: 1rem;
    }
    .back-to-site:hover {
        background-color: #f5f3ef;
        border-color: #d4cfc4;
    }
    .risk-card-high {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        border-radius: 1rem;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .risk-card-mid {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 1rem;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .risk-card-low {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 1rem;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. OpenAI 客户端
# ==========================================
client = OpenAI(
    api_key=st.secrets["OPENAI_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# ==========================================
# 3. 数据加载
# ==========================================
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
    
    df['price_segment'] = pd.cut(
        df['actual_price_num'],
        bins=[0, 500, 1500, 3000, 5000, float('inf')],
        labels=['超低价(≤500)', '低价(500-1500)', '中端(1500-3000)', '中高端(3000-5000)', '高端(>5000)']
    )
    return df

df = load_data()

# ==========================================
# 4. AI 报告生成（Prompt 已升级）
# ==========================================
def generate_ai_report(summary_data):
    prompt = f"""你是资深跨境电商选品战略顾问，擅长基于亚马逊评论数据做选品决策分析。

请基于以下真实数据，输出一份【选品决策报告】，直接给老板汇报，语言简洁有力，每条结论必须有数据支撑。

📊 基础数据
- 分析样本：{summary_data['total']:,} 条评论
- 平均评分：{summary_data['avg_rating']:.2f} / 5
- 差评率：{summary_data['bad_rate']:.1f}%
- 覆盖品牌：{summary_data['brands']}

📈 情感分布
- 好评：{summary_data['good']:,} 条（{summary_data['good']/summary_data['total']*100:.1f}%）
- 中评：{summary_data['neutral']:,} 条
- 差评：{summary_data['bad']:,} 条

⚠️ 品牌风险（差评率 Top3）
{summary_data['brand_risks']}

💰 价格段分布
{summary_data['price_dist']}

🔍 已知痛点分布（基于评论文本聚类）
- 电池/续航：13.3%（最大痛点）
- 卡顿/性能：8.7%
- 屏幕/显示：7.8%
- 售后/服务：7.5%
- 其他：62.7%

【格式要求 - 严格遵守】
1. 每个标题必须单独一行，格式为 `## 标题名`
2. 标题行后面必须空一行，再写正文
3. 不要在标题同一行写任何正文内容
4. 结论单独一行，用加粗

正确示例：
## 一、选品结论

**建议进入**

基于整体好评率高、差评率可控。

## 二、关键原因

1. ...
2. ...

【输出结构】
## 一、选品结论

**【建议进入 / 谨慎进入 / 不建议进入】**

（一句话核心结论）

## 二、关键原因（3条，必须带数据）

1. ...
2. ...
3. ...

## 三、机会点

- ...

## 四、风险提示

- ...

## 五、可落地的行动建议

1. ...
2. ...

要求：
- 不要废话，像投资人汇报
- 每个观点必须有具体数字支撑
- 如果差评率>10%，结论必须偏保守
"""
    try:
        response = client.chat.completions.create(
            model="qwen-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        report = response.choices[0].message.content
        
        # 清洗：确保 ## 标题格式正确
        import re
        # 把 "## 标题 正文" 拆成 "## 标题\n\n正文"
        report = re.sub(r'^(##\s+.+?)\s+([*（(])', r'\1\n\n\2', report, flags=re.MULTILINE)
        
        return report
    except Exception as e:
        return f"AI 分析暂不可用（错误：{str(e)}）"
# ==========================================
# 5. 页面配置
# ==========================================
st.set_page_config(
    page_title="AI 选品助手 · 数据洞察", 
    page_icon="✦",
    layout="wide"
)

# ==========================================
# 6. 公共计算（提前算好，各处复用）
# ==========================================
# 先算 sidebar 里的筛选
selected_brands = st.sidebar.multiselect(
    "选择品牌（可多选）",
    options=sorted(df['brand'].unique()),
    default=[]
)

if selected_brands:
    filtered_df = df[df['brand'].isin(selected_brands)]
else:
    filtered_df = df

# 核心指标
avg_rating = filtered_df['rating_num'].mean()
bad_rate = len(filtered_df[filtered_df['sentiment']=='差评']) / len(filtered_df) * 100
sentiment_counts = filtered_df['sentiment'].value_counts()

# 品牌风险数据
brand_stats = filtered_df.groupby('brand').agg(
    总评论数=('rating_num', 'count'),
    平均评分=('rating_num', 'mean'),
    差评数=('sentiment', lambda x: (x == '差评').sum())
).reset_index()
brand_stats['差评率%'] = (brand_stats['差评数'] / brand_stats['总评论数'] * 100).round(1)
brand_stats = brand_stats.sort_values('差评率%', ascending=False)

# 价格段数据
price_stats = filtered_df.groupby('price_segment', observed=True).agg(
    商品数量=('name', 'count'),
    平均评分=('rating_num', 'mean'),
    差评率=('sentiment', lambda x: (x == '差评').sum() / len(x) * 100)
).reset_index()

# ==========================================
# 7. 侧边栏（和 HTML 官网统一）
# ==========================================
with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 2rem; margin-top: 1rem;">
        <div style="width: 2.5rem; height: 2.5rem; background-color: #2d2a26; border-radius: 50%; display: flex; align-items: center; justify-content: center;">
            <span style="color: #faf9f7; font-size: 0.875rem;">✦</span>
        </div>
        <span style="font-family: 'Noto Serif SC', serif; font-weight: 600; font-size: 1.125rem; color: #2d2a26;">AI 选品助手</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # 返回官网
    st.markdown("""
    <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.75rem;">产品导航</p>
    <a href="https://c-c163.github.io/ai-product-selection/">
        ← 返回产品官网
    </a>
    """, unsafe_allow_html=True)
    
    # 数据筛选
    st.markdown("""
    <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.75rem; margin-top: 1.5rem;">数据筛选</p>
    """, unsafe_allow_html=True)
    
    # 这里已经在外面定义了 selected_brands，sidebar 里只显示结果
    if not selected_brands:
        st.caption("当前：全部品牌")
    else:
        st.caption(f"当前：{', '.join(selected_brands)}")
    
    st.markdown("---")
    
    # 功能状态
    st.markdown("""
    <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.75rem;">功能状态</p>
    <div style="display: flex; flex-direction: column; gap: 0.5rem; margin-bottom: 1.5rem;">
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 0.625rem; color: #c4a882; font-weight: 600; min-width: 1.5rem;">P0</span>
            <span style="font-size: 0.875rem; color: #2d2a26;">差评分析引擎</span>
        </div>
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 0.625rem; color: #c4a882; font-weight: 600; min-width: 1.5rem;">P1</span>
            <span style="font-size: 0.875rem; color: #2d2a26;">品牌风险预警</span>
        </div>
        <div style="display: flex; align-items: center; gap: 0.5rem;">
            <span style="font-size: 0.625rem; color: #c4a882; font-weight: 600; min-width: 1.5rem;">P1</span>
            <span style="font-size: 0.875rem; color: #2d2a26;">价格段分析</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # AI 洞察摘要
    st.markdown(f"""
    <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.75rem;">AI 分析摘要</p>
    <div style="background-color: white; border-radius: 0.75rem; padding: 1rem; border: 1px solid #e8e4dc;">
        <ul style="font-size: 0.8rem; color: #4a453d; line-height: 1.8; padding-left: 1.2rem; margin: 0;">
            <li>电池/续航是用户最大痛点（13.3%）</li>
            <li>中端价格段差评率反而最高</li>
            <li>品牌风险最高：{brand_stats.iloc[0]['brand'] if len(brand_stats)>0 else '-'}（{brand_stats.iloc[0]['差评率%'] if len(brand_stats)>0 else 0}%）</li>
        </ul>
    </div>
    <div style="margin-top: 0.75rem; text-align: center;">
        <span style="font-size: 0.75rem; color: #8a8275;">当前展示评论数</span>
        <div style="font-family: 'Noto Serif SC', serif; font-size: 1.5rem; font-weight: 700; color: #2d2a26;">{len(filtered_df):,}</div>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 8. 主页面标题区（和 HTML 官网一致）
# ==========================================
st.markdown(f"""
<div style="margin-bottom: 2rem; margin-top: 1rem;">
    <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.2em; text-transform: uppercase; margin-bottom: 0.75rem;">
        Live Demo · 核心数据概览
    </p>
    <h1 style="font-family: 'Noto Serif SC', serif; font-size: 2.5rem; font-weight: 700; color: #2d2a26; line-height: 1.2; margin-bottom: 0.75rem;">
        整体评价分布
    </h1>
    <p style="color: #8a8275; font-size: 0.875rem;">
        基于 {len(filtered_df):,} 条真实评论数据 · 实时 AI 分析
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 9. 核心指标卡片（3 列，和 HTML 对应）
# ==========================================
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("👍 好评数", f"{sentiment_counts.get('好评', 0):,}")
with c2:
    st.metric("😐 中评数", f"{sentiment_counts.get('中评', 0):,}")
with c3:
    st.metric("👎 差评数", f"{sentiment_counts.get('差评', 0):,}")

st.markdown("---")

# ==========================================
# 10. 选品结论 + AI 分析
# ==========================================
# 选品结论卡片
if bad_rate > 10:
    decision = "❌ 不建议进入"
    decision_color = "#dc2626"
elif bad_rate > 7:
    decision = "⚠️ 谨慎进入"
    decision_color = "#d97706"
else:
    decision = "✅ 建议进入"
    decision_color = "#059669"

st.markdown(f"""
<div style="background-color: white; border-radius: 1rem; padding: 1.5rem; border: 1px solid #e8e4dc; margin-bottom: 1.5rem;">
    <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem;">
        <div>
            <p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.5rem;">AI 选品结论</p>
            <div style="font-family: 'Noto Serif SC', serif; font-size: 1.75rem; font-weight: 700; color: {decision_color};">
                {decision}
            </div>
            <p style="font-size: 0.875rem; color: #8a8275; margin-top: 0.25rem;">
                差评率：{bad_rate:.1f}% · 平均评分：{avg_rating:.2f}
            </p>
        </div>
        <div style="text-align: right;">
            <div style="font-size: 0.75rem; color: #8a8275; margin-bottom: 0.25rem;">综合评分</div>
            <div style="font-family: 'Noto Serif SC', serif; font-size: 2.5rem; font-weight: 700; color: #2d2a26;">
                {avg_rating:.1f}<span style="font-size: 1rem; color: #8a8275;">/5</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# AI 深度报告
st.markdown("""
<p style="font-size: 0.75rem; color: #8a8275; letter-spacing: 0.1em; margin-bottom: 0.75rem;">🤖 AI 深度分析</p>
""", unsafe_allow_html=True)

top_risks = brand_stats.head(3)
brand_risks_str = "\n".join([f"- {row['brand']}: {row['差评率%']}%" for _, row in top_risks.iterrows()])
price_dist_str = "\n".join([f"- {row['price_segment']}: {row['商品数量']} 款，均分 {row['平均评分']:.2f}，差评率 {row['差评率']:.1f}%" for _, row in price_stats.iterrows()])

summary_data = {
    'total': len(filtered_df),
    'avg_rating': avg_rating,
    'bad_rate': bad_rate,
    'brands': '、'.join(selected_brands) if selected_brands else '全部品牌',
    'good': sentiment_counts.get('好评', 0),
    'neutral': sentiment_counts.get('中评', 0),
    'bad': sentiment_counts.get('差评', 0),
    'brand_risks': brand_risks_str,
    'price_dist': price_dist_str
}

with st.spinner("AI 正在分析数据..."):
    report = generate_ai_report(summary_data)
    
    # 容器开始（HTML）
    st.markdown("""
    <div style="background-color: white; border-radius: 1rem; padding: 1.5rem; border: 1px solid #e8e4dc;">
    """, unsafe_allow_html=True)
    
    # 核心：单独渲染 Markdown，确保 ## 标题被正确解析
    st.markdown(report)
    
    # 容器结束（HTML）
    st.markdown("</div>", unsafe_allow_html=True)
st.markdown("---")

# ==========================================
# 11. Tab 内容（4 个模块，对齐 HTML 功能）
# ==========================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 核心数据概览", 
    "🔍 差评深度分析", 
    "⚠️ 品牌风险评估", 
    "💰 价格段分析"
])

with tab1:
    st.markdown("""
    <p style="font-size: 0.875rem; color: #8a8275; margin-bottom: 1rem;">评分分布直方图</p>
    """, unsafe_allow_html=True)
    
    rating_dist = filtered_df['rating_num'].value_counts().sort_index()
    st.bar_chart(rating_dist, use_container_width=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("商品总数", len(filtered_df))
    with col2:
        st.metric("覆盖品牌数", filtered_df['brand'].nunique())
    with col3:
        st.metric("价格中位数", f"₹{filtered_df['actual_price_num'].median():.0f}")
    with col4:
        st.metric("好评占比", f"{sentiment_counts.get('好评',0)/len(filtered_df)*100:.1f}%")

with tab2:
    st.markdown("""
    <p style="font-size: 0.875rem; color: #8a8275; margin-bottom: 1rem;">差评问题分布 Top 5（基于评论文本聚类）</p>
    """, unsafe_allow_html=True)
    
    issue_data = {
        '问题类别': ['电池/续航', '卡顿/性能', '屏幕/显示', '售后/服务', '相机/拍照'],
        '提及次数': [54, 35, 31, 30, 22],
        '占比(%)': [13.3, 8.7, 7.8, 7.5, 5.5]
    }
    issue_df = pd.DataFrame(issue_data)
    
    st.bar_chart(issue_df.set_index('问题类别')['提及次数'], use_container_width=True)
    st.dataframe(issue_df, use_container_width=True, hide_index=True)

with tab3:
    st.markdown("""
    <p style="font-size: 0.875rem; color: #8a8275; margin-bottom: 1rem;">品牌风险实时监控（差评率 > 15% 标记为高风险）</p>
    """, unsafe_allow_html=True)
    
    # 卡片式展示前 3 个
    for _, row in brand_stats.head(3).iterrows():
        if row['差评率%'] >= 15:
            card_class = "risk-card-high"
            badge = "🔴 高风险"
            badge_color = "#dc2626"
        elif row['差评率%'] >= 10:
            card_class = "risk-card-mid"
            badge = "🟠 中高风险"
            badge_color = "#d97706"
        else:
            card_class = "risk-card-low"
            badge = "🟢 低风险"
            badge_color = "#059669"
            
        st.markdown(f"""
        <div class="{card_class}">
            <div style="display: flex; justify-content: space-between; align-items: start; margin-bottom: 0.75rem;">
                <div>
                    <div style="font-family: 'Noto Serif SC', serif; font-size: 1.25rem; font-weight: 700; color: #2d2a26;">{row['brand']}</div>
                    <div style="font-size: 0.875rem; color: #8a8275; margin-top: 0.25rem;">{row['总评论数']:,} 条评论 · 均分 {row['平均评分']:.2f}</div>
                </div>
                <span style="background-color: white; color: {badge_color}; padding: 0.25rem 0.75rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 600;">{badge}</span>
            </div>
            <div style="display: flex; align-items: baseline; gap: 0.5rem;">
                <span style="font-size: 1.75rem; font-weight: 700; color: {badge_color};">{row['差评率%']}%</span>
                <span style="font-size: 0.875rem; color: #8a8275;">差评率</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("查看全部品牌数据"):
        st.dataframe(brand_stats, use_container_width=True, hide_index=True)

with tab4:
    st.markdown("""
    <p style="font-size: 0.875rem; color: #8a8275; margin-bottom: 1rem;">价格段分布与评分关系</p>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<p style='font-size: 0.875rem; color: #4a453d; margin-bottom: 0.5rem;'>各价格段商品数量</p>", unsafe_allow_html=True)
        st.bar_chart(price_stats.set_index('price_segment')['商品数量'], use_container_width=True)
    with col2:
        st.markdown("<p style='font-size: 0.875rem; color: #4a453d; margin-bottom: 0.5rem;'>各价格段平均评分</p>", unsafe_allow_html=True)
        st.bar_chart(price_stats.set_index('price_segment')['平均评分'], use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.dataframe(price_stats, use_container_width=True, hide_index=True)

# ==========================================
# 12. Footer（和 HTML 官网统一）
# ==========================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 2rem 0; color: #8a8275; font-size: 0.875rem;">
    <p style="margin-bottom: 0.5rem;">© 2026 AI 选品助手 · 数据驱动的智能选品决策平台</p>
    <p style="font-size: 0.75rem;">用于求职展示 · 底层数据为演示数据集</p>
</div>
""", unsafe_allow_html=True)