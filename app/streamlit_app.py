import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ==================== 页面配置 ====================
st.set_page_config(page_title="Attrition.AI | 员工流失预测", layout="wide", initial_sidebar_state="collapsed")

# ==================== 注入全局与浅色风 CSS ====================
st.markdown("""
<style>
    /* 1. 全局重置为浅色模式 */
    .stApp { background-color: #FFFFFF; }
    .block-container { padding-top: 0 !important; padding-bottom: 0 !important; max-width: 100% !important; }
    header { visibility: hidden; }

    /* 2. 核心配色体系 */
    :root {
        --bg: #FFFFFF;
        --bg-soft: #F7F8FA;
        --card-bg: #FFFFFF;
        --text-main: #101114;
        --text-body: #374151;
        --text-muted: #6B7280;
        --border-color: #E6E8EB;
        --danger: #D93B30;
        --success: #1E9E5A;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
        color: var(--text-main);
    }

    /* ==================== Hero 首屏 ==================== */
    .hero-container {
        position: relative;
        min-height: 88vh;
        display: flex;
        flex-direction: column;
        background: radial-gradient(circle at 50% 0%, #F1F4F9 0%, #FFFFFF 62%);
        overflow: hidden;
        color: var(--text-main);
        padding-bottom: 40px;
        border-bottom: 1px solid var(--border-color);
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
        background: #FFFFFF; border: 1px solid var(--border-color);
        color: var(--text-muted); font-size: 0.85rem; margin-bottom: 24px;
        box-shadow: 0 1px 2px rgba(16,17,20,0.04);
    }
    .hero-title {
        font-size: clamp(3rem, 5vw, 4.5rem); font-weight: 600;
        line-height: 1.15; letter-spacing: -0.02em; margin-bottom: 24px;
        background: linear-gradient(180deg, #101114 0%, #4B5563 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-desc {
        font-size: 1.15rem; color: var(--text-muted); line-height: 1.7; margin-bottom: 40px;
    }

    /* 按钮（无下划线） */
    .hero-btn {
        background: #101114; color: #FFFFFF !important; font-weight: 600;
        text-decoration: none !important;
        padding: 14px 32px; border-radius: 100px;
        display: inline-flex; align-items: center; gap: 8px;
        box-shadow: 0 6px 18px rgba(16,17,20,0.12);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .hero-btn:hover { transform: translateY(-2px); box-shadow: 0 10px 26px rgba(16,17,20,0.18); text-decoration: none !important; }

    /* 右侧视觉锚点 */
    .hero-visual {
        flex: 1; height: 480px; position: relative;
        background: #FFFFFF; border: 1px solid var(--border-color);
        border-radius: 24px;
        box-shadow: 0 20px 50px rgba(16,17,20,0.08);
        overflow: hidden; transform: perspective(1000px) rotateY(-5deg) rotateX(2deg);
        animation: float 8s infinite ease-in-out alternate;
    }
    .hero-visual-header {
        padding: 15px 22px; border-bottom: 1px solid var(--border-color);
        background: #FAFBFC;
        display: flex; gap: 8px; align-items: center; color: var(--text-muted); font-size: 0.9rem;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: #D8DCE2; }
    .hero-visual-body { padding: 30px 34px; font-family: "SF Mono", ui-monospace, monospace; font-size: 0.9rem; color: #8A9099; }
    .code-line { margin-bottom: 12px; display: flex; gap: 16px; }
    .code-key { color: #101114; font-weight: 500; } .code-val { color: #8A9099; }

    @keyframes float {
        0% { transform: perspective(1000px) rotateY(-5deg) rotateX(2deg) translateY(0); }
        100% { transform: perspective(1000px) rotateY(-2deg) rotateX(0deg) translateY(-15px); }
    }

    /* ==================== 下方控制台 ==================== */
    .console-wrapper {
        background-color: var(--bg-soft); border-top: 1px solid var(--border-color);
        padding: 80px 60px; max-width: 1300px; margin: 0 auto;
    }

    /* 输入框与标签颜色修正 */
    .stSelectbox label, .stNumberInput label, .stFileUploader label {
        color: var(--text-body) !important; font-size: 0.92rem !important; font-weight: 500 !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important; border: 1px solid var(--border-color) !important;
        border-radius: 12px !important; color: var(--text-main) !important; min-height: 44px;
    }
    div[data-baseweb="select"] svg { color: #9AA1AA !important; fill: #9AA1AA !important; }
    div[data-baseweb="popover"] li { color: var(--text-main) !important; }
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important; border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
    }
    input { color: var(--text-main) !important; background-color: transparent !important; }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important; border: 1px dashed #CBD2DA !important;
        border-radius: 14px !important;
    }
    [data-testid="stFileUploaderDropzone"] small { color: var(--text-muted) !important; }

    .stButton > button, .stFormSubmitButton > button {
        width: 100%; border-radius: 12px !important; background-color: #101114 !important;
        color: #FFFFFF !important; font-weight: 600 !important; height: 50px !important;
        border: none !important; transition: all 0.2s !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 20px rgba(16,17,20,0.16) !important;
    }

    /* 单选框切换卡 */
    div[role="radiogroup"] { gap: 14px !important; }
    div[role="radiogroup"] label {
        background: #FFFFFF !important; padding: 12px 24px !important; border-radius: 12px !important;
        border: 1px solid var(--border-color) !important; cursor: pointer !important; transition: all 0.2s !important;
    }
    div[role="radiogroup"] label[data-checked="true"],
    div[role="radiogroup"] label:has(input:checked) {
        background: #101114 !important; border-color: #101114 !important;
    }
    div[role="radiogroup"] label[data-checked="true"] div,
    div[role="radiogroup"] label:has(input:checked) div { color: #FFFFFF !important; font-weight: 600 !important; }
    div[role="radiogroup"] label div { color: var(--text-muted) !important; font-weight: 500 !important; }

    /* 结果卡片 */
    .result-card {
        background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 20px;
        padding: 40px; text-align: center; box-shadow: 0 8px 24px rgba(16,17,20,0.06);
        display: flex; flex-direction: column; justify-content: center; height: 100%; min-height: 260px;
    }
    .result-label { font-size: 0.95rem; color: var(--text-muted); margin-bottom: 16px; }
    .result-score { font-size: 5.5rem; font-weight: 700; line-height: 1; margin-bottom: 24px; letter-spacing: -2px; }
    .result-score.danger { color: var(--danger); }
    .result-score.success { color: var(--success); }
    .result-tag {
        display: inline-block; padding: 8px 20px; border-radius: 100px; font-weight: 500; font-size: 0.9rem;
    }
    .result-tag.danger { background: #FDECEA; color: #B3261E; border: 1px solid #F8D2CD; }
    .result-tag.success { background: #E7F6EE; color: #137A46; border: 1px solid #CDEBD9; }

    /* 指标卡 */
    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--border-color); border-radius: 14px;
        padding: 16px 20px; box-shadow: 0 1px 2px rgba(16,17,20,0.04);
    }
    [data-testid="stMetricLabel"] p { color: var(--text-muted) !important; font-size: 0.85rem !important; }
    [data-testid="stMetricValue"] { color: var(--text-main) !important; }

    /* 表格 */
    [data-testid="stDataFrame"] { border: 1px solid var(--border-color); border-radius: 12px; overflow: hidden; }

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

# ==================== 数据与模型加载 ====================
MODEL_PATH = "models/attrition_pipeline.joblib"
DATA_PATH = "data/HR-Employee-Attrition.csv"

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_context():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours'])
    X = df.drop(columns=['Attrition'])
    # 默认值：数值取中位数、类别取众数（原来的"数据第一行"恰好是一名离职员工，偏得厉害）
    defaults = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            defaults[c] = float(X[c].median())
        else:
            defaults[c] = X[c].mode().iloc[0]
    stats = {
        "income_p25": float(X["MonthlyIncome"].quantile(0.25)),
        "income_p50": float(X["MonthlyIncome"].quantile(0.50)),
        "n_rows": int(len(df)),
        "attrition_rate": float((df["Attrition"] == "Yes").mean()),
        "roles": sorted(X["JobRole"].unique().tolist()),
    }
    return defaults, stats

bundle = load_bundle()
pipeline = bundle["pipeline"]
THRESHOLD = float(bundle.get("threshold", 0.5))
MODEL_NAME = bundle.get("model_name", type(pipeline[-1]).__name__)
CV_PR_AUC = float(bundle.get("cv_pr_auc", float("nan")))

defaults, stats = load_context()
required_cols = bundle.get("features") or list(defaults.keys())

# ==================== 渲染 Hero ====================
hero_html = f"""
<div class="hero-container">
<div class="nav-bar">
<div class="nav-logo">Attrition.AI</div>
</div>

<div class="hero-main">
<div class="hero-text">
<div class="hero-badge">✨ 基于机器学习的人才洞察引擎</div>
<h1 class="hero-title">模型即服务<br>预见人才流失</h1>
<div class="hero-desc">基于 {stats["n_rows"]} 条真实员工记录训练的分类模型，实时评估单名员工或整张花名册的离职风险。</div>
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
<div class="code-line"><span class="code-key">Model:</span> <span class="code-val">{MODEL_NAME}</span></div>
<div class="code-line"><span class="code-key">CV PR-AUC:</span> <span class="code-val">{CV_PR_AUC:.3f}</span></div>
<div class="code-line"><span class="code-key">Threshold:</span> <span class="code-val">{THRESHOLD:.2f}</span></div>
<div class="code-line" style="margin-top: 32px; color: #B0B6BF;"># 注入特征数据...</div>
<div class="code-line"><span class="code-key">OverTime:</span> <span class="code-val">"Yes"</span></div>
<div class="code-line"><span class="code-key">MonthlyIncome:</span> <span class="code-val">4500</span></div>
<div class="code-line"><span class="code-key">YearsAtCompany:</span> <span class="code-val">2</span></div>
<div class="code-line" style="margin-top: 32px; color: #101114;">&gt;&gt; 正在计算风险概率...</div>
</div>
</div>
</div>
</div>
"""
st.markdown(hero_html, unsafe_allow_html=True)

# ==================== 控制台区 ====================
st.markdown('<div id="app-main" class="console-wrapper">', unsafe_allow_html=True)

st.markdown('<h2 style="color:#101114; font-weight:600; letter-spacing:-0.5px; margin-bottom:8px;">预测控制台</h2>', unsafe_allow_html=True)
st.markdown('<p style="color:#6B7280; margin-bottom:40px;">选择预测模式，模型将实时为您评估员工的离职风险。</p>', unsafe_allow_html=True)

mode = st.radio("预测模式", ["单员工预测", "批量上传 (CSV)"], horizontal=True, label_visibility="collapsed")
st.markdown('<div style="margin-bottom: 30px;"></div>', unsafe_allow_html=True)

if mode == "单员工预测":
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<h3 style="color:#101114; font-size:1.2rem; margin-bottom:20px;">输入特征</h3>', unsafe_allow_html=True)
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                overtime = st.selectbox("是否加班 (OverTime)", ["Yes", "No"])
                job_satisfaction = st.selectbox("工作满意度 (JobSatisfaction)", [1, 2, 3, 4])
                job_level = st.selectbox("职级 (JobLevel)", [1, 2, 3, 4, 5], index=1)
                monthly_income = st.number_input("月收入 (MonthlyIncome)", min_value=1000, max_value=20000,
                                                 value=int(defaults["MonthlyIncome"]), step=500)
                distance = st.number_input("通勤距离 (DistanceFromHome)", min_value=1, max_value=29,
                                           value=int(defaults["DistanceFromHome"]))
            with c2:
                age = st.number_input("年龄 (Age)", min_value=18, max_value=60, value=int(defaults["Age"]))
                total_years = st.number_input("总工作年限 (TotalWorkingYears)", min_value=0, max_value=40,
                                              value=int(defaults["TotalWorkingYears"]))
                years_at_company = st.number_input("公司工龄 (YearsAtCompany)", min_value=0, max_value=40,
                                                   value=int(defaults["YearsAtCompany"]))
                job_role = st.selectbox("岗位 (JobRole)", stats["roles"],
                                        index=stats["roles"].index(defaults["JobRole"]))
                stock = st.selectbox("股票期权 (StockOptionLevel)", [0, 1, 2, 3],
                                     index=int(defaults["StockOptionLevel"]))
            submit = st.form_submit_button("生成预测结果")

    with col_right:
        st.markdown('<h3 style="color:#101114; font-size:1.2rem; margin-bottom:20px;">分析报告</h3>', unsafe_allow_html=True)
        if submit:
            # 其余未在表单中出现的特征，一律用全量数据的中位数/众数补齐
            row = defaults.copy()
            row.update({
                "OverTime": overtime, "JobSatisfaction": job_satisfaction, "JobLevel": job_level,
                "MonthlyIncome": monthly_income, "DistanceFromHome": distance, "Age": age,
                "TotalWorkingYears": total_years, "YearsAtCompany": years_at_company,
                "JobRole": job_role, "StockOptionLevel": stock,
            })
            prob = pipeline.predict_proba(pd.DataFrame([row]))[0][1]

            status_class = "danger" if prob >= THRESHOLD else "success"
            tag_text = "高风险：建议立即干预" if prob >= THRESHOLD else "低风险：当前状态稳定"

            result_html = f"""
<div class="result-card" style="margin-bottom: 24px; min-height: 220px;">
<div class="result-label">离职风险预测概率</div>
<div class="result-score {status_class}">{prob:.1%}</div>
<div class="result-tag {status_class}">{tag_text}</div>
<div style="color:#9AA1AA; font-size:0.78rem; margin-top:18px;">判定阈值 {THRESHOLD:.2f}</div>
</div>
"""
            st.markdown(result_html, unsafe_allow_html=True)

            # ==================== 洞察与建议生成 ====================
            if prob >= THRESHOLD:
                suggestions = []
                if overtime == "Yes":
                    suggestions.append("⚠️ <b>严重过载：</b>当前员工处于加班状态，这是离职的核心导火索之一。建议立刻评估其工作负荷，尝试分配副手或重新排期，并提供相应的加班补偿。")
                if monthly_income <= stats["income_p25"]:
                    suggestions.append("💰 <b>薪酬倒挂风险：</b>当前月收入已低于全体员工的 P25 分位，处于薪酬竞争力底部。建议 HR 审视该职位的市场薪资分位（P50），酌情启动普调或发放留任奖金。")
                elif monthly_income <= stats["income_p50"]:
                    suggestions.append("💵 <b>薪酬期望落差：</b>当前薪资低于公司中位数（P50），结合其高流失风险，建议在下一次绩效节点重点倾斜调薪资源。")
                if job_satisfaction <= 2:
                    suggestions.append("😔 <b>团队融入危机：</b>工作满意度偏低（1-2 分）。直属主管应尽快安排一场 1v1 面谈，探寻是否有人际摩擦或项目失去挑战性，必要时考虑内部转岗。")
                if distance >= 10:
                    suggestions.append("🚗 <b>通勤疲劳：</b>单程通勤距离较长，建议探讨是否可提供每周 1-2 天的混合办公（远程）福利，以缓解其精力消耗。")
                if years_at_company <= 2:
                    suggestions.append("📈 <b>新人生存期：</b>入职年限较短，可能处于「期望幻灭期」。建议安排资深导师（Mentor）带教，明确其未来 1 年的晋升路径。")
                if age >= 45 and total_years >= 20:
                    suggestions.append("🧭 <b>资深员工瓶颈：</b>资深且工龄长，流失成本高。建议关注其是否缺少新的成长曲线，可考虑专家序列晋升或跨团队带项目。")

                if not suggestions:
                    suggestions.append("🔍 <b>综合排查：</b>当前显性指标未触雷区，建议 HRBP 通过非正式沟通（如下午茶）了解其近期是否有重大生活变化或家庭压力。")

                suggestion_html = """
<div style="background: #FEF5F4; border: 1px solid #F7DAD6; border-radius: 16px; padding: 24px; animation: fadeUp 0.5s ease-out;">
<div style="color: #B3261E; font-weight: 600; font-size: 1.05rem; margin-bottom: 16px; display: flex; align-items: center; gap: 8px;">
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
留任策略建议
</div>
<ul style="margin: 0; padding-left: 20px; color: #4B5563; font-size: 0.95rem; line-height: 1.7; display: flex; flex-direction: column; gap: 12px;">
"""
                for s in suggestions:
                    suggestion_html += f"<li>{s}</li>"
                suggestion_html += "</ul></div>"
                st.markdown(suggestion_html, unsafe_allow_html=True)
            else:
                st.markdown("""
<div style="background: #F1FAF5; border: 1px dashed #BFE6D2; border-radius: 16px; padding: 24px; text-align: center; color: #137A46; font-size: 0.95rem;">
该员工各项指标健康，建议继续保持当前的关怀频率，并给予充分的成长空间。
</div>
""", unsafe_allow_html=True)
        else:
            placeholder_html = """
<div class="result-card">
<div class="result-label">离职风险预测概率</div>
<div class="result-score" style="color: #D8DCE2;">--%</div>
<div class="result-tag" style="background: #F3F4F6; color: #9AA1AA; border: 1px solid #EAECEF;">等待输入特征</div>
</div>
"""
            st.markdown(placeholder_html, unsafe_allow_html=True)

elif mode == "批量上传 (CSV)":
    st.markdown('<h3 style="color:#101114; font-size:1.2rem; margin-bottom:20px;">上传数据文件</h3>', unsafe_allow_html=True)
    st.markdown('<p style="color:#6B7280; font-size:0.9rem; margin-bottom:20px;">请上传包含训练特征的 CSV 文件，系统将自动生成全员分析报告。</p>', unsafe_allow_html=True)

    uploaded = st.file_uploader("", type="csv", label_visibility="collapsed")
    if uploaded:
        df = pd.read_csv(uploaded)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"数据文件缺少必要字段：{missing}")
        else:
            # 1. 只取模型认识的列，过滤掉 CSV 里多余的 EmpID 或 TrueAttrition
            df_model = df[required_cols]

            # 2. 预测概率并写回原表
            probs = pipeline.predict_proba(df_model)[:, 1]
            df["离职概率"] = probs
            df["预测结果"] = np.where(probs >= THRESHOLD, "离职", "留任")

            # 3. 概览指标
            n_total = len(df)
            n_high = int((probs >= THRESHOLD).sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("总人数", f"{n_total}")
            m2.metric("高风险人数", f"{n_high}")
            m3.metric("高风险占比", f"{n_high / n_total:.1%}")

            # 4. 全量结果表
            st.dataframe(df, use_container_width=True, height=400)

            # 5. 下载按钮
            st.download_button(
                "⬇️ 下载全量分析结果",
                df.to_csv(index=False).encode("utf-8-sig"),
                "attrition_predictions.csv",
                "text/csv"
            )

st.markdown('</div>', unsafe_allow_html=True)
