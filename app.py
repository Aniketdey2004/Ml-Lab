import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, classification_report

st.set_page_config(page_title="SG5 — Purchasing Intention Predictor", layout="wide", page_icon="🛒")
st.title("🛒 Online Shopper Purchasing Intention Predictor")
st.caption("SG5 | ANN / MLP Model | Online Shoppers Dataset")

# ── Load artifacts ──────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model   = pickle.load(open("saved_model/mlp_model.pkl", "rb"))
    scaler  = pickle.load(open("saved_model/scaler.pkl", "rb"))
    le_vt   = pickle.load(open("saved_model/le_visitor.pkl", "rb"))
    feat_cols = pickle.load(open("saved_model/feature_columns.pkl", "rb"))
    return model, scaler, le_vt, feat_cols

@st.cache_data
def load_data():
    return pd.read_csv("dataset/online_shoppers_intention.csv")

model, scaler, le_vt, feat_cols = load_artifacts()
df_raw = load_data()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 EDA", "🔧 Preprocessing", "🤖 Model", "📈 Metrics", "🎯 Predict"])

# ── Tab 1: EDA ──────────────────────────────────────────────────────────────
with tab1:
    st.header("Exploratory Data Analysis")
    st.write(f"Dataset shape: **{df_raw.shape[0]} rows × {df_raw.shape[1]} columns**")
    st.dataframe(df_raw.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Distribution")
        fig, ax = plt.subplots()
        df_raw['Revenue'].value_counts().plot.bar(
            color=['#EF5350','#66BB6A'], ax=ax, edgecolor='black')
        ax.set_xticklabels(['No Purchase','Purchase'], rotation=0)
        ax.set_ylabel("Count")
        st.pyplot(fig)
        st.info("⚠️ Dataset is imbalanced — ~84% did NOT purchase. SMOTE addresses this in preprocessing.")
    with col2:
        st.subheader("Month-wise Purchase Rate")
        month_map = {'Feb':2,'Mar':3,'May':5,'June':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
        df_plot = df_raw.copy()
        df_plot['Month_num'] = df_plot['Month'].map(month_map)
        month_rev = df_plot.groupby('Month')['Revenue'].mean().sort_index() * 100
        fig2, ax2 = plt.subplots()
        month_rev.plot.bar(ax=ax2, color='steelblue', edgecolor='black')
        ax2.set_ylabel("Purchase Rate (%)")
        ax2.tick_params(axis='x', rotation=45)
        st.pyplot(fig2)

    st.subheader("Correlation Heatmap")
    num_df = df_raw.select_dtypes(include='number')
    fig3, ax3 = plt.subplots(figsize=(12,6))
    sns.heatmap(num_df.corr(), cmap='coolwarm', center=0,
                annot=True, fmt='.2f', linewidths=0.3, ax=ax3, annot_kws={'size':7})
    st.pyplot(fig3)

# ── Tab 2: Preprocessing ────────────────────────────────────────────────────
with tab2:
    st.header("Preprocessing Pipeline")
    steps = {
        "Step": ["1. Remove Duplicates/Nulls","2. Map Month → Integer","3. Label Encode VisitorType",
                 "4. Boolean → 0/1","5. StandardScaler","6. SMOTE Oversampling"],
        "Why": ["Clean data quality","Ordinal encoding for months","Numeric encoding for tree/NN models",
                "Make booleans numeric","ANN sensitive to feature scale","Balance ~84/16 class split"]
    }
    st.table(pd.DataFrame(steps))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Before SMOTE")
        fig4, ax4 = plt.subplots()
        df_raw['Revenue'].value_counts().plot.pie(
            autopct='%1.1f%%', labels=['No Purchase','Purchase'],
            colors=['#EF5350','#66BB6A'], ax=ax4)
        ax4.set_ylabel("")
        st.pyplot(fig4)
    with col2:
        st.subheader("After SMOTE (Balanced)")
        fig5, ax5 = plt.subplots()
        pd.Series([1, 1], index=['No Purchase','Purchase']).plot.pie(
            autopct='50.0%%', colors=['#EF5350','#66BB6A'], ax=ax5)
        ax5.set_ylabel("")
        st.pyplot(fig5)

# ── Tab 3: Model ────────────────────────────────────────────────────────────
with tab3:
    st.header("MLP Model Architecture")
    arch = {
        "Layer": ["Input Layer","Hidden Layer 1","Hidden Layer 2","Hidden Layer 3","Output Layer"],
        "Neurons": [len(feat_cols), 128, 64, 32, 1],
        "Activation": ["—","ReLU","ReLU","ReLU","Sigmoid (binary)"],
        "Purpose": ["Raw features","Complex pattern extraction","Feature abstraction",
                    "High-level features","Purchase probability"]
    }
    st.table(pd.DataFrame(arch))

    params = {
        "Parameter": ["hidden_layer_sizes","activation","solver","alpha","early_stopping",
                      "learning_rate","max_iter"],
        "Value": ["(128, 64, 32)","relu","adam","0.0001","True","adaptive","300"],
        "Why": ["Deep enough to capture non-linear feature interactions",
                "Avoids vanishing gradient; fast convergence",
                "Adaptive momentum optimizer; works well for most ANN tasks",
                "L2 regularization to prevent overfitting",
                "Stop training when validation score stops improving",
                "Reduce LR when training plateaus",
                "Max training epochs — early stopping kicks in earlier"]
    }
    st.table(pd.DataFrame(params))

    st.subheader("Training Loss Curve")
    st.image("loss_curve.png")


# ── Tab 4: Metrics ──────────────────────────────────────────────────────────
with tab4:
    st.header("Model Evaluation Metrics")
    st.image("confusion_roc.png")
    st.subheader("Feature Importance")
    st.image("feature_importance.png")


# ── Tab 5: Prediction ───────────────────────────────────────────────────────
with tab5:
    st.header("🎯 Live Purchase Prediction")
    st.write("Adjust the session details below and click **Predict**.")

    with st.form("pred_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            admin = st.slider("Administrative Pages Visited", 0, 20, 2)
            admin_dur = st.slider("Admin Duration (sec)", 0.0, 3000.0, 80.0)
            info = st.slider("Informational Pages", 0, 15, 1)
            info_dur = st.slider("Info Duration (sec)", 0.0, 2000.0, 30.0)
            prod = st.slider("Product Related Pages", 0, 100, 20)
            prod_dur = st.slider("Product Duration (sec)", 0.0, 10000.0, 1500.0)
        with col2:
            bounce = st.slider("Bounce Rate", 0.0, 0.2, 0.01, step=0.005)
            exit_r = st.slider("Exit Rate", 0.0, 0.2, 0.02, step=0.005)
            page_val = st.slider("Page Values", 0.0, 400.0, 20.0)
            special = st.selectbox("Special Day Closeness", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            weekend = st.checkbox("Weekend Session", value=False)
        with col3:
            month_sel = st.selectbox("Month", ['Feb','Mar','May','June','Jul','Aug','Sep','Oct','Nov','Dec'])
            visitor = st.selectbox("Visitor Type", ['Returning_Visitor','New_Visitor','Other'])
            os_sel = st.selectbox("Operating System (1-8)", list(range(1, 9)), index=1)
            browser = st.selectbox("Browser (1-13)", list(range(1, 14)), index=1)
            region = st.selectbox("Region (1-9)", list(range(1, 10)), index=0)
            traffic = st.selectbox("Traffic Type (1-20)", list(range(1, 21)), index=1)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        month_map2 = {'Feb':2,'Mar':3,'May':5,'June':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
        visitor_map = {'New_Visitor':0,'Other':1,'Returning_Visitor':2}
        input_data = pd.DataFrame([{
            'Administrative': admin, 'Administrative_Duration': admin_dur,
            'Informational': info, 'Informational_Duration': info_dur,
            'ProductRelated': prod, 'ProductRelated_Duration': prod_dur,
            'BounceRates': bounce, 'ExitRates': exit_r,
            'PageValues': page_val, 'SpecialDay': special,
            'Month': month_map2[month_sel], 'OperatingSystems': os_sel,
            'Browser': browser, 'Region': region, 'TrafficType': traffic,
            'VisitorType': visitor_map[visitor], 'Weekend': int(weekend)
        }])[feat_cols]

        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0][1]

        if prediction == 1:
            st.success(f"## ✅ Likely to Purchase!  \nPurchase Probability: **{probability*100:.1f}%**")
        else:
            st.error(f"## ❌ Unlikely to Purchase  \nPurchase Probability: **{probability*100:.1f}%**")

        st.progress(float(probability))

