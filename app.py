
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import pickle
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Climate Risk Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: #1e2130;
        border: 1px solid #2d3250;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .risk-low      { color: #3fb950; font-weight: bold; font-size: 24px; }
    .risk-moderate { color: #d29922; font-weight: bold; font-size: 24px; }
    .risk-high     { color: #f78166; font-weight: bold; font-size: 24px; }
    .risk-critical { color: #ff4444; font-weight: bold; font-size: 24px; }
    .section-title {
        font-size: 22px;
        font-weight: bold;
        color: #58a6ff;
        border-bottom: 2px solid #21262d;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }
    .info-box {
        background: #161b22;
        border-left: 4px solid #3fb950;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 10px 0;
    }
    div[data-testid="stSidebarContent"] {
        background-color: #161b22;
    }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURES = [
    "temperature", "humidity", "rainfall_mm", "wind_speed",
    "pressure_hpa", "soil_moisture", "heat_index", "drought_index"
]
RISK_TARGETS = ["flood_risk", "heatwave_risk", "drought_risk"]
RISK_ORDER   = ["Low", "Moderate", "High", "Critical"]
RISK_COLORS  = {"Low":"#3fb950","Moderate":"#d29922","High":"#f78166","Critical":"#ff4444"}
RISK_EMOJI   = {"Low":"🟢","Moderate":"🟡","High":"🟠","Critical":"🔴"}

PLT_STYLE = {
    "figure.facecolor":"#0e1117","axes.facecolor":"#161b22",
    "axes.edgecolor":"#30363d","axes.labelcolor":"#e6edf3",
    "xtick.color":"#8b949e","ytick.color":"#8b949e",
    "text.color":"#e6edf3","grid.color":"#21262d",
    "grid.linestyle":"--","font.family":"monospace"
}
plt.rcParams.update(PLT_STYLE)

# ── Session state ─────────────────────────────────────────────────────────────
for key in ["df","models","le","scaler","trained","best_model_name"]:
    if key not in st.session_state:
        st.session_state[key] = None
st.session_state.setdefault("trained", False)

# ── Helper functions ──────────────────────────────────────────────────────────
def generate_synthetic(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    locations = ["Mumbai","Houston","Cairo","Jakarta","Phoenix",
                 "Dhaka","Sao Paulo","Lagos","Delhi","Bangkok"]
    records = []
    for _ in range(n):
        loc = rng.choice(locations)
        if loc in ["Mumbai","Jakarta","Dhaka","Bangkok"]:
            temp=rng.normal(32,4); humid=rng.normal(78,10)
            rain=rng.exponential(80); soil=rng.normal(60,12); drought=rng.beta(2,5)
        elif loc in ["Phoenix","Cairo"]:
            temp=rng.normal(40,6); humid=rng.normal(22,8)
            rain=rng.exponential(8); soil=rng.normal(18,8); drought=rng.beta(5,2)
        else:
            temp=rng.normal(28,6); humid=rng.normal(55,15)
            rain=rng.exponential(40); soil=rng.normal(38,14); drought=rng.beta(2,3)

        wind=rng.exponential(18); pres=rng.normal(1008,12)
        hi=temp+0.33*humid/100*temp-4

        def lbl(s):
            if s>0.70: return "Critical"
            if s>0.50: return "High"
            if s>0.30: return "Moderate"
            return "Low"

        records.append({
            "location":      loc,
            "temperature":   round(float(np.clip(temp,10,55)),2),
            "humidity":      round(float(np.clip(humid,5,99)),2),
            "rainfall_mm":   round(float(np.clip(rain,0,400)),2),
            "wind_speed":    round(float(np.clip(wind,0,80)),2),
            "pressure_hpa":  round(float(np.clip(pres,970,1040)),2),
            "soil_moisture": round(float(np.clip(soil,0,100)),2),
            "heat_index":    round(float(np.clip(hi,10,65)),2),
            "drought_index": round(float(np.clip(drought,0,1)),3),
            "flood_risk":    lbl((rain/200)*0.5+(humid/100)*0.3+(soil/100)*0.2),
            "heatwave_risk": lbl((temp/50)*0.5+(hi/60)*0.3+(1-humid/100)*0.2),
            "drought_risk":  lbl(drought*0.5+(1-rain/300)*0.3+(1-soil/100)*0.2),
        })
    return pd.DataFrame(records)

def train_all_models(df):
    le = LabelEncoder()
    le.fit(RISK_ORDER)
    scaler = StandardScaler()
    X = df[FEATURES].fillna(df[FEATURES].median()).values

    trained_models = {}
    best_f1, best_name = 0, ""

    for target in RISK_TARGETS:
        y = le.transform(df[target])
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
        Xtr_sc = scaler.fit_transform(Xtr)
        Xte_sc = scaler.transform(Xte)

        model_zoo = {
            "Random Forest":       RandomForestClassifier(n_estimators=200,max_depth=12,random_state=42,n_jobs=-1),
            "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100,learning_rate=0.1,random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000,random_state=42),
            "KNN":                 KNeighborsClassifier(n_neighbors=9),
            "SVM":                 SVC(kernel="rbf",C=10,probability=True,random_state=42),
            "Neural Network":      MLPClassifier(hidden_layer_sizes=(128,64),max_iter=300,random_state=42,early_stopping=True),
        }

        results = {}
        for name, model in model_zoo.items():
            Xtr_use = Xtr_sc if name in ["Logistic Regression","KNN","SVM","Neural Network"] else Xtr
            Xte_use = Xte_sc if name in ["Logistic Regression","KNN","SVM","Neural Network"] else Xte
            model.fit(Xtr_use, ytr)
            pred = model.predict(Xte_use)
            acc  = accuracy_score(yte, pred)
            f1   = f1_score(yte, pred, average="weighted")
            results[name] = {"model":model,"Xte":Xte_use,"yte":yte,"pred":pred,"acc":acc,"f1":f1}

        best = max(results, key=lambda k: results[k]["f1"])
        if results[best]["f1"] > best_f1:
            best_f1, best_name = results[best]["f1"], best

        trained_models[target] = {"results":results,"best":best,"X":X,"Xsc":scaler.transform(X),"le":le}

    return trained_models, le, scaler, best_name

def risk_color_html(level):
    c = RISK_COLORS.get(level,"#888")
    return f'<span style="color:{c};font-weight:bold;font-size:20px;">{RISK_EMOJI.get(level,"")} {level}</span>'

# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌍 Climate Risk AI")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Home",
        "📂 Load Data",
        "🔍 Explore Data",
        "🤖 Train Models",
        "📊 Model Results",
        "🔮 Predict Risk",
        "🗺️ Location Dashboard",
        "💾 Export"
    ])
    st.markdown("---")
    if st.session_state.df is not None:
        st.success(f"✅ Data loaded\n{len(st.session_state.df):,} records")
    if st.session_state.trained:
        st.success("✅ Models trained")
    st.markdown("---")
    st.caption("Built with Streamlit + Scikit-learn")

# ═══════════════════════════════════════════════════════════════════════════════
#  HOME
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🌍 AI Climate Risk Prediction System")
    st.markdown("### Predict Flood · Heatwave · Drought Risk using Machine Learning")
    st.markdown("---")

    col1,col2,col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>🌊</h2>
            <h3>Flood Risk</h3>
            <p style="color:#8b949e">Detects areas prone to flooding based on rainfall & soil moisture</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h2>🔥</h2>
            <h3>Heatwave Risk</h3>
            <p style="color:#8b949e">Identifies dangerous heat conditions from temperature & humidity</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h2>🏜️</h2>
            <h3>Drought Risk</h3>
            <p style="color:#8b949e">Monitors water scarcity using drought index & rainfall patterns</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🚀 How to use this app:")
    steps = [
        ("📂 Step 1", "Load Data", "Upload your CSV or use synthetic data"),
        ("🔍 Step 2", "Explore Data", "View charts and understand your dataset"),
        ("🤖 Step 3", "Train Models", "Train 6 ML algorithms on your data"),
        ("📊 Step 4", "Model Results", "Compare accuracy and pick best model"),
        ("🔮 Step 5", "Predict Risk", "Enter climate values and get predictions"),
        ("🗺️ Step 6", "Dashboard", "See risk levels by location"),
    ]
    for icon,title,desc in steps:
        st.markdown(f"""
        <div class="info-box">
            <b>{icon} — {title}</b><br>
            <span style="color:#8b949e">{desc}</span>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Load Data":
    st.markdown('<div class="section-title">📂 Load Climate Dataset</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🧪 Use Synthetic Data", "📁 Upload My CSV"])

    with tab1:
        st.info("Auto-generates 3,000 realistic climate records for 10 cities worldwide.")
        n = st.slider("Number of records", 500, 5000, 3000, 500)
        if st.button("🚀 Generate Dataset", type="primary"):
            with st.spinner("Generating climate data..."):
                st.session_state.df = generate_synthetic(n)
                st.session_state.trained = False
            st.success(f"✅ Generated {n:,} records!")
            st.dataframe(st.session_state.df.head(10), use_container_width=True)

    with tab2:
        st.info("Upload a CSV with columns like: temperature, humidity, rainfall_mm, wind_speed, pressure_hpa, soil_moisture, heat_index, drought_index")
        uploaded = st.file_uploader("Choose CSV file", type=["csv"])
        if uploaded:
            df_raw = pd.read_csv(uploaded)
            df_raw.columns = df_raw.columns.str.lower().str.strip().str.replace(" ","_")
            missing_feats = [f for f in FEATURES if f not in df_raw.columns]
            if missing_feats:
                st.warning(f"Missing columns: {missing_feats}. They will be filled with 0.")
                for f in missing_feats:
                    df_raw[f] = 0
            for t in RISK_TARGETS:
                if t not in df_raw.columns:
                    st.error(f"Missing risk column: {t}. Please add it or use synthetic data.")
                    st.stop()
            st.session_state.df = df_raw
            st.session_state.trained = False
            st.success(f"✅ Loaded {len(df_raw):,} records, {df_raw.shape[1]} columns")
            st.dataframe(df_raw.head(10), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  EXPLORE DATA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Explore Data":
    st.markdown('<div class="section-title">🔍 Exploratory Data Analysis</div>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Please load data first from the Load Data page.")
        st.stop()

    df = st.session_state.df

    # Filter by location
    if "location" in df.columns:
        locs = ["All Locations"] + sorted(df["location"].unique().tolist())
        sel_loc = st.selectbox("Filter by Location", locs)
        if sel_loc != "All Locations":
            df = df[df["location"] == sel_loc]

    st.markdown(f"**Showing {len(df):,} records**")
    st.markdown("---")

    # Stats
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Avg Temperature", f"{df['temperature'].mean():.1f}°C")
    col3.metric("Avg Rainfall", f"{df['rainfall_mm'].mean():.1f}mm")
    col4.metric("Avg Humidity", f"{df['humidity'].mean():.1f}%")

    st.markdown("---")

    # Risk distribution
    st.subheader("📊 Risk Level Distribution")
    col1,col2,col3 = st.columns(3)
    for col, target, title in zip([col1,col2,col3], RISK_TARGETS,
                                   ["Flood Risk","Heatwave Risk","Drought Risk"]):
        with col:
            counts = df[target].value_counts().reindex(RISK_ORDER, fill_value=0)
            fig, ax = plt.subplots(figsize=(4,3))
            bars = ax.bar(counts.index, counts.values,
                         color=[RISK_COLORS[r] for r in RISK_ORDER], edgecolor="#0e1117", linewidth=0.8)
            ax.set_title(title, fontweight="bold", fontsize=11)
            ax.set_ylabel("Count")
            ax.grid(axis="y", alpha=0.3)
            for bar, val in zip(bars, counts.values):
                ax.text(bar.get_x()+bar.get_width()/2, val+2, str(val),
                       ha="center", va="bottom", fontsize=8, color="#8b949e")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    st.markdown("---")

    # Correlation heatmap
    st.subheader("🔗 Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,6))
    corr = df[FEATURES].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, ax=ax, linewidths=0.5, linecolor="#0e1117")
    ax.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Feature distributions
    st.subheader("📈 Feature Distributions")
    feat_sel = st.selectbox("Select Feature", FEATURES)
    fig, ax = plt.subplots(figsize=(10,4))
    for lvl in RISK_ORDER:
        subset = df[df["flood_risk"]==lvl][feat_sel]
        ax.hist(subset, bins=30, alpha=0.6, color=RISK_COLORS[lvl], label=f"Flood: {lvl}", edgecolor="none")
    ax.set_xlabel(feat_sel.replace("_"," ").title())
    ax.set_ylabel("Count")
    ax.set_title(f"{feat_sel.replace('_',' ').title()} Distribution by Flood Risk", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("📋 Raw Data Preview")
    st.dataframe(df[FEATURES + RISK_TARGETS].head(50), use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  TRAIN MODELS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Train Models":
    st.markdown('<div class="section-title">🤖 Train ML Models</div>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Please load data first.")
        st.stop()

    st.markdown("""
    <div class="info-box">
        Training <b>6 Machine Learning algorithms</b> on your climate data to predict
        Flood, Heatwave and Drought risk levels.
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    col1,col2 = st.columns(2)
    with col1:
        st.markdown("**Models that will be trained:**")
        for m in ["🌲 Random Forest","📈 Gradient Boosting","📉 Logistic Regression",
                  "👥 K-Nearest Neighbours","⚡ SVM","🧠 Neural Network"]:
            st.markdown(f"- {m}")
    with col2:
        st.markdown("**For each of these targets:**")
        for t in ["🌊 Flood Risk","🔥 Heatwave Risk","🏜️ Drought Risk"]:
            st.markdown(f"- {t}")

    st.markdown("---")
    if st.button("🚀 Start Training", type="primary"):
        progress = st.progress(0, text="Starting training...")
        status   = st.empty()

        with st.spinner("Training in progress — this takes about 30 seconds..."):
            try:
                status.info("⏳ Training Random Forest...")
                progress.progress(20, "Training models (1/6)...")
                models, le, scaler, best_name = train_all_models(st.session_state.df)
                progress.progress(100, "Done!")
                st.session_state.models    = models
                st.session_state.le        = le
                st.session_state.scaler    = scaler
                st.session_state.trained   = True
                st.session_state.best_model_name = best_name
                status.empty()
                st.success("✅ All models trained successfully!")
                st.balloons()

                # Quick summary
                st.markdown("### 📊 Quick Results:")
                for target in RISK_TARGETS:
                    best = models[target]["best"]
                    acc  = models[target]["results"][best]["acc"]
                    f1   = models[target]["results"][best]["f1"]
                    st.markdown(f"**{target.replace('_',' ').title()}** → Best: `{best}` | Accuracy: `{acc:.3f}` | F1: `{f1:.3f}`")
            except Exception as e:
                st.error(f"Training failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Results":
    st.markdown('<div class="section-title">📊 Model Comparison & Results</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("⚠️ Please train models first.")
        st.stop()

    models = st.session_state.models
    le     = st.session_state.le

    target_sel = st.selectbox("Select Risk Type", RISK_TARGETS,
                               format_func=lambda x: x.replace("_"," ").title())
    res = models[target_sel]["results"]
    best_name = models[target_sel]["best"]

    # Comparison table
    st.subheader("📋 All Models Comparison")
    rows = []
    for name, r in res.items():
        rows.append({"Model":name, "Accuracy":f"{r['acc']:.4f}",
                     "F1 Score":f"{r['f1']:.4f}", "Best":"🏆" if name==best_name else ""})
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

    st.markdown("---")

    # Bar chart comparison
    st.subheader("📊 Accuracy & F1 Comparison")
    names  = list(res.keys())
    accs   = [res[n]["acc"] for n in names]
    f1s    = [res[n]["f1"]  for n in names]

    fig, ax = plt.subplots(figsize=(11,4))
    x = np.arange(len(names)); w = 0.35
    b1 = ax.bar(x-w/2, accs, w, label="Accuracy", color="#3fb950", edgecolor="#0e1117")
    b2 = ax.bar(x+w/2, f1s,  w, label="F1 Score",  color="#79c0ff", edgecolor="#0e1117")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ","\n") for n in names], fontsize=8)
    ax.set_ylim(0,1.1); ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison — {target_sel.replace('_',' ').title()}", fontweight="bold")
    ax.legend(); ax.grid(axis="y",alpha=0.3)
    ax.axhline(0.9,color="#ff4444",linestyle="--",linewidth=0.8,alpha=0.5)
    for bar in [*b1,*b2]:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
               f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7, color="#8b949e")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")

    # Confusion matrix
    st.subheader(f"🔬 Confusion Matrix — Best Model: {best_name}")
    best_res = res[best_name]
    cm = confusion_matrix(best_res["yte"], best_res["pred"])
    fig, ax = plt.subplots(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.5, linecolor="#0e1117", ax=ax)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("Actual",    fontweight="bold")
    ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")

    # Classification report
    st.subheader("📋 Classification Report")
    report = classification_report(best_res["yte"], best_res["pred"],
                                    target_names=le.classes_, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.markdown("---")

    # Feature importance
    st.subheader("🎯 Feature Importance (Random Forest)")
    rf_model = res["Random Forest"]["model"]
    imp = rf_model.feature_importances_
    idx = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.barh([FEATURES[i].replace("_"," ").title() for i in idx],
            imp[idx], color="#79c0ff", edgecolor="#0e1117")
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance", fontweight="bold")
    ax.grid(axis="x",alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  PREDICT RISK
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Risk":
    st.markdown('<div class="section-title">🔮 Live Risk Prediction</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("⚠️ Please train models first.")
        st.stop()

    st.markdown("### Enter Climate Readings:")
    st.markdown("---")

    col1,col2 = st.columns(2)
    with col1:
        temperature   = st.slider("🌡️ Temperature (°C)",     10.0, 55.0, 32.0, 0.5)
        humidity      = st.slider("💧 Humidity (%)",           5.0, 99.0, 70.0, 1.0)
        rainfall_mm   = st.slider("🌧️ Rainfall (mm)",          0.0,400.0, 80.0, 5.0)
        wind_speed    = st.slider("💨 Wind Speed (km/h)",       0.0, 80.0, 20.0, 1.0)
    with col2:
        pressure_hpa  = st.slider("🔽 Pressure (hPa)",       970.0,1040.0,1008.0,1.0)
        soil_moisture = st.slider("🌱 Soil Moisture (%)",      0.0,100.0, 50.0, 1.0)
        heat_index    = st.slider("🥵 Heat Index (°C)",       10.0, 65.0, 35.0, 0.5)
        drought_index = st.slider("🏜️ Drought Index (0-1)",    0.0,  1.0,  0.3, 0.01)

    st.markdown("---")

    if st.button("🔮 Predict Risk Now", type="primary"):
        X_new = np.array([[temperature, humidity, rainfall_mm, wind_speed,
                           pressure_hpa, soil_moisture, heat_index, drought_index]])
        le      = st.session_state.le
        models  = st.session_state.models
        scaler  = st.session_state.scaler

        st.markdown("## 🚨 Prediction Results")
        st.markdown("---")

        col1,col2,col3 = st.columns(3)
        cols = [col1,col2,col3]
        titles = ["🌊 Flood Risk","🔥 Heatwave Risk","🏜️ Drought Risk"]

        for col, target, title in zip(cols, RISK_TARGETS, titles):
            with col:
                clf  = models[target]["results"][models[target]["best"]]["model"]
                pred = le.classes_[clf.predict(X_new)[0]]
                prob = clf.predict_proba(X_new)[0]

                st.markdown(f"**{title}**")
                st.markdown(risk_color_html(pred), unsafe_allow_html=True)
                st.markdown("**Probabilities:**")

                fig, ax = plt.subplots(figsize=(4,2.5))
                bars = ax.bar(le.classes_, prob,
                             color=[RISK_COLORS[c] for c in RISK_ORDER],
                             edgecolor="#0e1117", linewidth=0.8)
                ax.set_ylim(0,1.1); ax.set_ylabel("Probability")
                ax.set_title(title.split(" ",1)[1], fontsize=9, fontweight="bold")
                ax.grid(axis="y",alpha=0.3)
                for bar, val in zip(bars, prob):
                    ax.text(bar.get_x()+bar.get_width()/2, val+0.02,
                           f"{val:.0%}", ha="center", fontsize=9, fontweight="bold",
                           color=RISK_COLORS[RISK_ORDER[list(prob).index(val)]])
                pred_idx = list(le.classes_).index(pred)
                bars[pred_idx].set_edgecolor("#ffffff"); bars[pred_idx].set_linewidth(2)
                plt.tight_layout()
                st.pyplot(fig); plt.close()

        st.markdown("---")

        # Safety recommendations
        st.markdown("### 🛡️ Safety Recommendations")
        recs = {
            "flood_risk": {
                "Critical": ["🚨 Evacuate immediately to higher ground","📞 Call emergency services","🏠 Turn off electricity at mains"],
                "High":     ["⚠️ Move valuables to upper floors","📦 Prepare emergency kit","🚗 Keep vehicle on high ground"],
                "Moderate": ["👀 Monitor weather alerts","🧱 Check drainage around property","📱 Keep emergency contacts ready"],
                "Low":      ["✅ No immediate action needed","📰 Stay informed via local news"]
            },
            "heatwave_risk": {
                "Critical": ["🏥 Seek air-conditioned shelter immediately","💧 Drink water every 15 minutes","🚫 Avoid all outdoor activity"],
                "High":     ["🌡️ Stay indoors between 11am-4pm","💧 Stay well hydrated","👕 Wear light loose clothing"],
                "Moderate": ["☀️ Use sunscreen outdoors","💧 Drink extra fluids","🧢 Wear a hat outside"],
                "Low":      ["✅ Normal precautions sufficient","💧 Stay hydrated"]
            },
            "drought_risk": {
                "Critical": ["🚱 Implement emergency water rationing","🌾 Protect livestock and crops urgently","📞 Contact local water authority"],
                "High":     ["💧 Reduce water usage by 30%","🌱 Mulch garden beds to retain moisture","🚿 Take shorter showers"],
                "Moderate": ["🚿 Fix leaking taps","🌿 Water garden at night","♻️ Reuse water where possible"],
                "Low":      ["✅ Normal water usage is fine","🌱 Good time to conserve water"]
            }
        }

        col1,col2,col3 = st.columns(3)
        clf_flood = models["flood_risk"]["results"][models["flood_risk"]["best"]]["model"]
        clf_heat  = models["heatwave_risk"]["results"][models["heatwave_risk"]["best"]]["model"]
        clf_drought=models["drought_risk"]["results"][models["drought_risk"]["best"]]["model"]
        f_pred = le.classes_[clf_flood.predict(X_new)[0]]
        h_pred = le.classes_[clf_heat.predict(X_new)[0]]
        d_pred = le.classes_[clf_drought.predict(X_new)[0]]

        with col1:
            st.markdown("**🌊 Flood Actions**")
            for r in recs["flood_risk"].get(f_pred,[]):
                st.markdown(f"- {r}")
        with col2:
            st.markdown("**🔥 Heatwave Actions**")
            for r in recs["heatwave_risk"].get(h_pred,[]):
                st.markdown(f"- {r}")
        with col3:
            st.markdown("**🏜️ Drought Actions**")
            for r in recs["drought_risk"].get(d_pred,[]):
                st.markdown(f"- {r}")

# ═══════════════════════════════════════════════════════════════════════════════
#  LOCATION DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Location Dashboard":
    st.markdown('<div class="section-title">🗺️ Location Risk Dashboard</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("⚠️ Please train models first.")
        st.stop()
    if "location" not in st.session_state.df.columns:
        st.warning("No location column found in dataset.")
        st.stop()

    df      = st.session_state.df
    models  = st.session_state.models
    le      = st.session_state.le
    X_all   = df[FEATURES].fillna(df[FEATURES].median()).values
    score_map = {"Low":1,"Moderate":2,"High":3,"Critical":4}

    df_copy = df.copy()
    for target in RISK_TARGETS:
        clf = models[target]["results"][models[target]["best"]]["model"]
        df_copy[target+"_pred"] = le.classes_[clf.predict(X_all)]
        df_copy[target+"_score"] = df_copy[target+"_pred"].map(score_map)

    loc_risk = df_copy.groupby("location")[
        ["flood_risk_score","heatwave_risk_score","drought_risk_score"]
    ].mean().round(2)
    loc_risk.columns = ["Flood","Heatwave","Drought"]
    loc_risk["Overall"] = loc_risk.mean(axis=1).round(2)
    loc_risk = loc_risk.sort_values("Overall", ascending=False)

    # Top risk cities
    st.subheader("🏙️ Cities Ranked by Overall Risk")
    col1,col2,col3 = st.columns(3)
    col1.markdown(f"**🥇 Highest Risk:** {loc_risk.index[0]}")
    col2.markdown(f"**🥈 2nd Highest:** {loc_risk.index[1] if len(loc_risk)>1 else 'N/A'}")
    col3.markdown(f"**🟢 Lowest Risk:** {loc_risk.index[-1]}")

    st.markdown("---")

    # Heatmap
    st.subheader("🔥 Risk Heatmap by Location")
    fig, ax = plt.subplots(figsize=(10,5))
    sns.heatmap(loc_risk[["Flood","Heatwave","Drought"]], annot=True, fmt=".2f",
                cmap="YlOrRd", vmin=1, vmax=4, ax=ax,
                linewidths=0.5, linecolor="#0e1117",
                cbar_kws={"label":"Risk Score (1=Low 4=Critical)"})
    ax.set_title("Location Risk Heatmap", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")

    # Grouped bar
    st.subheader("📊 Risk Scores by Location")
    fig, ax = plt.subplots(figsize=(12,5))
    x=np.arange(len(loc_risk)); w=0.25
    ax.bar(x-w, loc_risk["Flood"],    w, label="Flood",    color="#79c0ff", edgecolor="#0e1117")
    ax.bar(x,   loc_risk["Heatwave"], w, label="Heatwave", color="#f78166", edgecolor="#0e1117")
    ax.bar(x+w, loc_risk["Drought"],  w, label="Drought",  color="#d29922", edgecolor="#0e1117")
    ax.set_xticks(x)
    ax.set_xticklabels(loc_risk.index, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Avg Risk Score (1=Low, 4=Critical)")
    ax.set_title("Climate Risk by Location", fontweight="bold")
    ax.legend(); ax.grid(axis="y",alpha=0.3)
    ax.axhline(3, color="#ff4444", linestyle="--", alpha=0.5, linewidth=0.8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")
    st.subheader("📋 Full Risk Table")
    st.dataframe(loc_risk, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💾 Export":
    st.markdown('<div class="section-title">💾 Export Models & Results</div>', unsafe_allow_html=True)
    if not st.session_state.trained:
        st.warning("⚠️ Please train models first.")
        st.stop()

    st.markdown("### Download your trained models and results")
    st.markdown("---")

    models = st.session_state.models
    le     = st.session_state.le
    scaler = st.session_state.scaler

    col1,col2 = st.columns(2)

    with col1:
        st.markdown("**🤖 Download ML Models**")
        for target in RISK_TARGETS:
            best_name = models[target]["best"]
            clf = models[target]["results"][best_name]["model"]
            buf = io.BytesIO()
            pickle.dump(clf, buf)
            buf.seek(0)
            st.download_button(
                label=f"⬇️ {target.replace('_',' ').title()} Model (.pkl)",
                data=buf, file_name=f"{target}_model.pkl",
                mime="application/octet-stream"
            )

    with col2:
        st.markdown("**📊 Download Results**")
        rows = []
        for target in RISK_TARGETS:
            res = models[target]["results"]
            best= models[target]["best"]
            for name, r in res.items():
                rows.append({"Risk Type":target,"Model":name,
                             "Accuracy":round(r["acc"],4),"F1 Score":round(r["f1"],4),
                             "Best":"Yes" if name==best else "No"})
        results_df = pd.DataFrame(rows)
        csv = results_df.to_csv(index=False)
        st.download_button("⬇️ Model Comparison CSV", csv,
                          file_name="model_results.csv", mime="text/csv")

        if st.session_state.df is not None:
            data_csv = st.session_state.df.to_csv(index=False)
            st.download_button("⬇️ Dataset CSV", data_csv,
                              file_name="climate_dataset.csv", mime="text/csv")

    st.markdown("---")
    st.markdown("### 📋 Final Summary")
    for target in RISK_TARGETS:
        best_name = models[target]["best"]
        acc = models[target]["results"][best_name]["acc"]
        f1  = models[target]["results"][best_name]["f1"]
        st.markdown(f"- **{target.replace('_',' ').title()}** → `{best_name}` | Acc: `{acc:.3f}` | F1: `{f1:.3f}`")
