import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==================== 页面配置 ====================
st.set_page_config(page_title="Attrition.AI | 员工流失预测", layout="wide", initial_sidebar_state="collapsed")

# ==================== 注入全局与暗黑风 CSS ====================
st.markdown("""
<style>
    /* 1. 全局重置为暗黑模式 */
    .stApp { background-color: #050505; }
    .block-container { padding-top: 0 !important; padding-bottom: 0 !important; max-width: 100% !important; }
    header {visibility: hidden;}
    
    /* 2. 核心配色体系 */
    :root {
        --bg-color: #050505;
        --card-bg: #111111;
        --text-main: #FFFFFF;
        --text-muted: #888888;
        --border-color: #222222;
        --accent-color: #FFFFFF;
    }
    
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    /* ==================== Hero 首屏 ==================== */
    .hero-container {
        position: relative;
        min-height: 90vh;
        display: flex;
        flex-direction: column;
        background: radial-gradient(circle at 50% 0%, #1a1a1a 0%, #050505 60%);
        overflow: hidden;
        color: var(--text-main);
        padding-bottom: 40px;
    }

    /* 顶部导航（极简） */
    .nav-bar {
        display: flex; align-items: center;
        padding: 32px 60px; z-index: 10;
    }
    .nav-logo { font-size: 1.5rem; font-weight: 600; letter-spacing: -0.5px; }

    /* 主视觉区 */
    .hero-main {
        flex: 1; display: flex; align-items: center; justify-content: space-between;
        max-width: 1300px; margin: 0 auto; padding: 0 60px; width: 100%; gap: 60px;
    }
    
    /* 左侧文案 */
    .hero-text { flex: 1; max-width: 600px; z-index: 2; }
    .hero-badge {
        display: inline-block; padding: 6px 14px; border-radius: 20px;
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        color: var(--text-muted); font-size: 0.85rem; margin-bottom: 24px;
    }
    .hero-title {
        font-size: clamp(3rem, 5vw, 4.5rem); font-weight: 600;
        line-height: 1.15; letter-spacing: -0.02em; margin-bottom: 24px;
        background: linear-gradient(180deg, #FFFFFF 0%, #A0A0A0 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-desc {
        font-size: 1.2rem; color: var(--text-muted); line-height: 1.6; margin-bottom: 40px;
    }
    
    /* 按钮（无下划线） */
    .hero-btn {
        background: var(--accent-color); color: #000 !important; font-weight: 600;
        text-decoration: none !important;
        padding: 14px 32px; border-radius: 100px;
        display: inline-flex; align-items: center; gap: 8px;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .hero-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(255,255,255,0.2); text-decoration: none !important; }

    /* 右侧视觉锚点 */
    .hero-visual {
        flex: 1; height: 480px; position: relative;
        background: rgba(20,20,20,0.6); border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px; backdrop-filter: blur(20px);
        box-shadow: -20px 20px 60px rgba(0,0,0,0.5);
        overflow: hidden; transform: perspective(1000px) rotateY(-5deg) rotateX(2deg);
        animation: float 8s infinite ease-in-out alternate;
    }
    .hero-visual-header {
        padding: 16px 24px; border-bottom: 1px solid rgba(255,255,255,0.05);
        display: flex; gap: 8px; align-items: center; color: var(--text-muted); font-size: 0.9rem;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: #333; }
    .hero-visual-body { padding: 32px; font-family: "SF Mono", monospace; font-size: 0.9rem; color: #888; }
    .code-line { margin-bottom: 12px; display: flex; gap: 16px; }
    .code-key { color: #FFF; } .code-val { color: #555; }

    @keyframes float {
        0% { transform: perspective(1000px) rotateY(-5deg) rotateX(2deg) translateY(0); }
        100% { transform: perspective(1000px) rotateY(-2deg) rotateX(0deg) translateY(-15px); }
    }

    /* ==================== 下方控制台 ==================== */
    .console-wrapper {
        background-color: #0A0A0A; border-top: 1px solid var(--border-color);
        padding: 80px 60px; max-width: 1300px; margin: 0 auto;
    }
    
    /* 输入框与标签颜色修正 */
    .stSelectbox label, .stNumberInput label, .stFileUploader label {
        color: #D0D0D0 !important; font-size: 0.95rem !important; font-weight: 500 !important;
    }
    .stSelectbox > div > div, .stNumberInput > div > div {
        border-radius: 12px !important; border: 1px solid #333 !important;
        background-color: var(--card-bg) !important; color: #FFF !important;
    }
    div[data-baseweb="select"] > div { color: #FFF !important; background-color: #111 !important; }
    input { color: #FFF !important; }
    
    .stButton > button {
        width: 100%; border-radius: 12px !important; background-color: #FFF !important;
        color: #000 !important; font-weight: 600 !important; height: 50px !important;
        border: none !important; transition: all 0.2s !important;
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(255,255,255,0.1) !important; }

    /* 单选框切换卡 */
    div[role="radiogroup"] { gap: 16px !important; }
    div[role="radiogroup"] label {
        background: #111 !important; padding: 12px 24px !important; border-radius: 12px !important;
        border: 1px solid #333 !important; cursor: pointer !important; transition: all 0.2s !important;
    }
    div[role="radiogroup"] label[data-checked="true"] {
        background: #FFF !important; border-color: #FFF !important;
    }
    div[role="radiogroup"] label[data-checked="true"] div { color: #000 !important; font-weight: 600 !important; }
    div[role="radiogroup"] label div { color: #888 !important; font-weight: 500 !important; }

    /* 结果卡片 */
    .result-card {
        background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 20px;
        padding: 40px; text-align: center; box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        display: flex; flex-direction: column; justify-content: center; height: 100%; min-height: 260px;
    }
    .result-label { font-size: 1rem; color: var(--text-muted); margin-bottom: 16px; }
    .result-score { font-size: 5.5rem; font-weight: 700; line-height: 1; margin-bottom: 24px; letter-spacing: -2px;}
    .result-score.danger { color: #FF4D4F; text-shadow: 0 0 30px rgba(255,77,79,0.3); }
    .result-score.success { color: #52C41A; text-shadow: 0 0 30px rgba(82,196,26,0.3); }
    .result-tag {
        display: inline-block; padding: 8px 20px; border-radius: 100px; font-weight: 500; font-size: 0.9rem;
    }
    .result-tag.danger { background: rgba(255,77,79,0.1); color: #FF4D4F; border: 1px solid rgba(255,77,79,0.2); }
    .result-tag.success { background: rgba(82,196,26,0.1); color: #52C41A; border: 1px solid rgba(82,196,26,0.2); }

    /* 响应式 */
    @media (max-width: 1024px) {
        .hero-main { flex-direction: column; padding-top: 40px; text-align: center; }
        .hero-text { margin-bottom: 40px; }
        .hero-visual { display: none; }
        .nav-bar { padding: 20px 24px; }
        .console-wrapper { padding: 40px 24px; }
    }
    
    @keyframes fadeUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
</style>
""", unsafe_allow_html=True)

# ==================== 渲染 Hero ====================
hero_html = """
<div class="hero-container">
<div class="nav-bar">
<div class="nav-logo">Attrition.AI</div>
</div>

<div class="hero-main">
<div class="hero-text">
<div class="hero-badge">✨ 基于机器学习的人才洞察引擎</div>
<h1 class="hero-title">模型即服务<br>预见人才流失</h1>
<div class="hero-desc">输入核心特征，实时获取 1470+ 员工数据的深度分析与离职概率评估。</div>
<a href="#app-main" class="hero-btn">启动预测控制台</a>
</div>

<div class="hero-visual">
<div class="hero-visual-header">
<div class="dot" style="background:#FF5F56;"></div>
<div class="dot" style="background:#FFBD2E;"></div>
<div class="dot" style="background:#27C93F;"></div>
<span style="margin-left: 16px;">Attrition Playground</span>
</div>
<div class="hero-visual-body">
<div class="code-line"><span class="code-key">Model:</span> <span class="code-val">RandomForestClassifier</span></div>
<div class="code-line"><span class="code-key">Estimators:</span> <span class="code-val">200</span></div>
<div class="code-line"><span class="code-key">Max Depth:</span> <span class="code-val">15</span></div>
<div class="code-line" style="margin-top: 32px; color: #A0A0A0;"># 注入特征数据...</div>
<div class="code-line"><span class="code-key">OverTime:</span> <span class="code-val">"Yes"</span></div>
<div class="code-line"><span class="code-key">MonthlyIncome:</span> <span class="code-val">4500</span></div>
<div class="code-line"><span class="code-key">YearsAtCompany:</span> <span class="code-val">2</span></div>
<div class="code-line" style="margin-top: 32px; color: #FFF;">>> 正在计算风险概率...</div>
</div>
</div>
</div>
</div>
"""
st.markdown(hero_html, unsafe_allow_html=True)

# ==================== 数据与模型加载 ====================
@st.cache_resource
def load_model():
    return joblib.load("models/attrition_pipeline.joblib")

@st.cache_data
def load_template():
    df = pd.read_csv("data/HR-Employee-Attrition.csv")
    df = df.drop(columns=['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'])
    return df.drop(columns=['Attrition']).iloc[0].to_dict()

pipeline = load_model()
template = load_template()
required_cols = list(template.keys())

# ==================== 控制台区 ====================
st.markdown('<div id="app-main" class="console-wrapper">', unsafe_allow_html=True)

st.markdown('<h2 style="color:#FFF; font-weight:600; letter-spacing:-0.5px; margin-bottom:8px;">预测控制台</h2>', unsafe_allow_html=True)
st.markdown('<p style="color:#888; margin-bottom:40px;">选择预测模式，模型将实时为您评估员工的离职风险。</p>', unsafe_allow_html=True)

mode = st.radio("预测模式", ["单员工预测", "批量上传 (CSV)"], horizontal=True, label_visibility="collapsed")
st.markdown('<div style="margin-bottom: 30px;"></div>', unsafe_allow_html=True)

if mode == "单员工预测":
    col_left, col_right = st.columns([1, 1], gap="large")
    
    with col_left:
        st.markdown('<h3 style="color:#FFF; font-size:1.2rem; margin-bottom:20px;">输入特征</h3>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            overtime = st.selectbox("是否加班 (OverTime)", ["Yes", "No"])
            job_satisfaction = st.selectbox("工作满意度 (JobSatisfaction)", [1, 2, 3, 4])
            monthly_income = st.number_input("月收入 (MonthlyIncome)", min_value=0, value=5000, step=1000)
            years_at_company = st.number_input("公司工龄 (YearsAtCompany)", min_value=0, value=3)
            distance = st.number_input("通勤距离 (DistanceFromHome)", min_value=1, value=5)
            submit = st.form_submit_button("生成预测结果")

    with col_right:
        st.markdown('<h3 style="color:#FFF; font-size:1.2rem; margin-bottom:20px;">分析报告</h3>', unsafe_allow_html=True)
        if submit:
            row = template.copy()
            row.update({
                "OverTime": overtime, "MonthlyIncome": monthly_income, "Age": 30,
                "YearsAtCompany": years_at_company, "JobRole": "Sales Executive",
                "JobLevel": 2, "DistanceFromHome": distance, "JobSatisfaction": job_satisfaction,
            })
            prob = pipeline.predict_proba(pd.DataFrame([row]))[0][1]
            
            status_class = "danger" if prob >= 0.5 else "success"
            tag_text = "高风险：建议立即干预" if prob >= 0.5 else "低风险：当前状态稳定"
            
            result_html = f"""
<div class="result-card" style="margin-bottom: 24px; min-height: 220px;">
<div class="result-label">离职风险预测概率</div>
<div class="result-score {status_class}">{prob:.1%}</div>
<div class="result-tag {status_class}">{tag_text}</div>
</div>
"""
            st.markdown(result_html, unsafe_allow_html=True)
            
            # ==================== AI 洞察与建议生成 ====================
            if prob >= 0.5:
                suggestions = []
                if overtime == "Yes":
                    suggestions.append("⚠️ <b>严重过载：</b>当前员工长期处于加班状态，这是离职的核心导火索。建议立刻评估其工作负荷，尝试分配副手或重新排期，并提供相应的加班补偿。")
                if monthly_income < 4000:
                    suggestions.append("💰 <b>薪酬倒挂风险：</b>月收入低于 4000，处于薪酬竞争力底部。建议 HR 审视该职位的市场薪资分位（P50），酌情启动普调或发放留任奖金。")
                elif monthly_income < 6000:
                    suggestions.append("💵 <b>薪酬期望落差：</b>当前薪资处于市场中低水平，结合其高流失风险，建议在下一次绩效节点重点倾斜调薪资源。")
                if job_satisfaction <= 2:
                    suggestions.append("😔 <b>团队融入危机：</b>工作满意度偏低（1-2分）。直属主管应尽快安排一场 1v1 面谈，探寻是否有人际摩擦或项目失去挑战性，必要时考虑内部转岗。")
                if distance >= 10:
                    suggestions.append("🚗 <b>通勤疲劳：</b>单程通勤距离较长，建议探讨是否可提供每周 1-2 天的混合办公（远程）福利，以缓解其精力消耗。")
                if years_at_company <= 2:
                    suggestions.append("📈 <b>新人生存期：</b>入职年限较短，可能处于「期望幻灭期」。建议安排资深导师（Mentor）进行带教，明确其未来 1 年的晋升路径。")
                
                if not suggestions:
                    suggestions.append("🔍 <b>综合排查：</b>当前显性指标未触雷区，建议 HRBP 通过非正式沟通（如下午茶）了解其近期是否有重大生活变化或家庭压力。")

                suggestion_html = """
<div style="background: rgba(255,77,79,0.05); border: 1px solid rgba(255,77,79,0.2); border-radius: 16px; padding: 24px; animation: fadeUp 0.5s ease-out;">
<div style="color: #FF4D4F; font-weight: 600; font-size: 1.05rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
AI 留任策略建议
</div>
<ul style="margin: 0; padding-left: 20px; color: #CCC; font-size: 0.95rem; line-height: 1.7; display: flex; flex-direction: column; gap: 12px;">
"""
                for s in suggestions:
                    suggestion_html += f"<li>{s}</li>"
                suggestion_html += "</ul></div>"
                st.markdown(suggestion_html, unsafe_allow_html=True)
            else:
                st.markdown("""
<div style="background: rgba(82,196,26,0.05); border: 1px dashed rgba(82,196,26,0.3); border-radius: 16px; padding: 24px; text-align: center; color: #52C41A; font-size: 0.95rem;">
该员工各项指标健康，建议继续保持当前的关怀频率，并给予充分的成长空间。
</div>
""", unsafe_allow_html=True)
        else:
            placeholder_html = """
<div class="result-card">
<div class="result-label">离职风险预测概率</div>
<div class="result-score" style="color: #333;">--%</div>
<div class="result-tag" style="background: #222; color: #666;">等待输入特征</div>
</div>
"""
            st.markdown(placeholder_html, unsafe_allow_html=True)

elif mode == "批量上传 (CSV)":
    st.markdown('<h3 style="color:#FFF; font-size:1.2rem; margin-bottom:20px;">上传数据文件</h3>', unsafe_allow_html=True)
    st.markdown('<p style="color:#888; font-size:0.9rem; margin-bottom:20px;">请上传包含训练特征的 CSV 文件，系统将自动生成全员分析报告。</p>', unsafe_allow_html=True)
    
    uploaded = st.file_uploader("", type="csv", label_visibility="collapsed")
    if uploaded:
        df = pd.read_csv(uploaded)
        # 检查缺失列
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"数据文件缺少必要字段：{missing}")
        else:
            # 1. 强制提取模型认识的列，过滤掉 CSV 里多余的 EmpID 或 TrueAttrition
            df_model = df[required_cols]
            
            # 2. 预测概率并写回原表
            probs = pipeline.predict_proba(df_model)[:, 1]
            df["离职概率"] = probs
            df["预测结果"] = np.where(probs >= 0.5, "离职", "留任")
            
            # 3. 使用原生 dataframe（去掉上色代码，防止云端环境崩溃）
            st.dataframe(df, use_container_width=True, height=400)
            
            # 4. 下载按钮
            st.download_button(
                "⬇️ 下载全量分析结果", 
                df.to_csv(index=False).encode("utf-8-sig"), 
                "attrition_predictions.csv", 
                "text/csv"
            )
            
<<<<<<< HEAD
st.markdown('</div>', unsafe_allow_html=True)
=======
st.markdown('</div>', unsafe_allow_html=True)
>>>>>>> 6fe121e226b8bb22d7df17d08e2db0bc29976005
