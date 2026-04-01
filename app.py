import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score,
                              classification_report, accuracy_score,
                              precision_score, recall_score, f1_score,
                              ConfusionMatrixDisplay)

st.set_page_config(page_title="SG5 — Purchasing Intention Predictor", layout="wide", page_icon="🛒")
st.title("🛒 Online Shopper Purchasing Intention Predictor")
st.caption("SG5 | ANN / MLP Model | Online Shoppers Dataset")

# ── Load artifacts ──────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model     = pickle.load(open("saved_model/mlp_model.pkl", "rb"))
    scaler    = pickle.load(open("saved_model/scaler.pkl", "rb"))
    le_vt     = pickle.load(open("saved_model/le_visitor.pkl", "rb"))
    feat_cols = pickle.load(open("saved_model/feature_columns.pkl", "rb"))
    return model, scaler, le_vt, feat_cols

@st.cache_data
def load_data():
    return pd.read_csv("dataset/online_shoppers_intention.csv")

model, scaler, le_vt, feat_cols = load_artifacts()
df_raw = load_data()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📊 EDA", "🔧 Preprocessing", "🤖 Model", "🎯 Predict", "📈 Metrics"])

# ── Tab 1: EDA ──────────────────────────────────────────────────────────────
with tab1:
    st.header("Exploratory Data Analysis")
    st.write(f"Dataset shape: **{df_raw.shape[0]} rows × {df_raw.shape[1]} columns**")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown("---")

    # Plot 1: Revenue Distribution
    st.subheader("1. Target Variable Distribution (Revenue)")
    revenue_counts = df_raw['Revenue'].value_counts()
    fig1, ax1 = plt.subplots(figsize=(5, 3))
    bars = ax1.bar(['No Purchase\n(False)', 'Purchase\n(True)'],
                   revenue_counts.values, color=['#EF5350', '#66BB6A'], edgecolor='black')
    ax1.set_title('Target Variable Distribution (Revenue)', fontweight='bold')
    ax1.set_ylabel('Count')
    for i, v in enumerate(revenue_counts.values):
        ax1.text(i, v + 50, f'{v}\n({v/len(df_raw)*100:.1f}%)', ha='center', fontweight='bold')
    plt.tight_layout()
    col_p1, _ = st.columns([1, 1])
    with col_p1:
        st.pyplot(fig1)
    plt.close(fig1)
    st.info("⚠️ Dataset is imbalanced — ~84% did NOT purchase. SMOTE addresses this in preprocessing.")

    st.markdown("---")

    # Plot 2: Month-wise Purchase Rate
    st.subheader("2. Purchase Rate by Month (%)")
    month_order = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    month_rev = df_raw.groupby('Month')['Revenue'].mean().reindex(
        [m for m in month_order if m in df_raw['Month'].unique()]) * 100
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    ax2.bar(month_rev.index, month_rev.values, color='steelblue', edgecolor='black')
    ax2.set_title('Purchase Rate by Month (%)', fontweight='bold')
    ax2.set_ylabel('Purchase Rate (%)')
    ax2.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    col_p2, _ = st.columns([1, 1])
    with col_p2:
        st.pyplot(fig2)
    plt.close(fig2)

    st.markdown("---")

    # Plot 3: Visitor Type vs Purchase Rate
    st.subheader("3. Purchase Rate by Visitor Type (%)")
    vt_rev = df_raw.groupby('VisitorType')['Revenue'].mean() * 100
    fig3, ax3 = plt.subplots(figsize=(5, 3))
    ax3.bar(vt_rev.index, vt_rev.values,
            color=['#FFA726', '#42A5F5', '#AB47BC'], edgecolor='black')
    ax3.set_title('Purchase Rate by Visitor Type (%)', fontweight='bold')
    ax3.set_ylabel('Purchase Rate (%)')
    ax3.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    col_p3, _ = st.columns([1, 1])
    with col_p3:
        st.pyplot(fig3)
    plt.close(fig3)

    st.markdown("---")

    # Plot 4: PageValues Distribution by Revenue
    st.subheader("4. PageValues Distribution by Revenue")
    fig4, ax4 = plt.subplots(figsize=(6, 3))
    ax4.hist(df_raw[df_raw['Revenue'] == True]['PageValues'],
             bins=50, alpha=0.7, color='green', label='Purchased')
    ax4.hist(df_raw[df_raw['Revenue'] == False]['PageValues'],
             bins=50, alpha=0.7, color='red', label='Not Purchased')
    ax4.set_title('PageValues Distribution by Revenue', fontweight='bold')
    ax4.set_xlabel('PageValues')
    ax4.set_ylabel('Frequency')
    ax4.legend()
    ax4.set_xlim(0, 200)
    plt.tight_layout()
    col_p4, _ = st.columns([1, 1])
    with col_p4:
        st.pyplot(fig4)
    plt.close(fig4)

    st.markdown("---")

    # Plot 5: Weekend vs Weekday Purchase Rate
    st.subheader("5. Purchase Rate: Weekday vs Weekend (%)")
    weekend_rev = df_raw.groupby('Weekend')['Revenue'].mean() * 100
    fig5, ax5 = plt.subplots(figsize=(4, 3))
    ax5.bar(['Weekday', 'Weekend'], weekend_rev.values,
            color=['#29B6F6', '#FF7043'], edgecolor='black')
    ax5.set_title('Purchase Rate: Weekday vs Weekend (%)', fontweight='bold')
    ax5.set_ylabel('Purchase Rate (%)')
    plt.tight_layout()
    col_p5, _ = st.columns([1, 1])
    with col_p5:
        st.pyplot(fig5)
    plt.close(fig5)

    st.markdown("---")

    # Plot 6: Correlation Heatmap
    st.subheader("6. Feature Correlation Heatmap")
    num_cols = df_raw.select_dtypes(include=np.number).columns.tolist()
    corr = df_raw[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig6, ax6 = plt.subplots(figsize=(8, 4))
    sns.heatmap(corr, ax=ax6, mask=mask, cmap='coolwarm', center=0,
                annot=False, linewidths=0.3, cbar_kws={'shrink': 0.7})
    ax6.set_title('Feature Correlation Heatmap', fontweight='bold')
    ax6.tick_params(axis='x', rotation=45, labelsize=7)
    ax6.tick_params(axis='y', labelsize=7)
    plt.tight_layout()
    col_p6, _ = st.columns([3, 1])
    with col_p6:
        st.pyplot(fig6)
    plt.close(fig6)

# ── Tab 2: Preprocessing ────────────────────────────────────────────────────
with tab2:
    st.header("Preprocessing Pipeline")
    steps = {
        "Step": ["1. Remove Duplicates/Nulls", "2. Map Month → Integer",
                 "3. Label Encode VisitorType", "4. Boolean → 0/1",
                 "5. StandardScaler", "6. SMOTE Oversampling"],
        "Why": ["Clean data quality", "Ordinal encoding for months",
                "Numeric encoding for tree/NN models", "Make booleans numeric",
                "ANN sensitive to feature scale", "Balance ~84/16 class split"]
    }
    st.table(pd.DataFrame(steps))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Before SMOTE")
        fig4, ax4 = plt.subplots()
        df_raw['Revenue'].value_counts().plot.pie(
            autopct='%1.1f%%', labels=['No Purchase', 'Purchase'],
            colors=['#EF5350', '#66BB6A'], ax=ax4)
        ax4.set_ylabel("")
        st.pyplot(fig4)
        plt.close(fig4)
    with col2:
        st.subheader("After SMOTE (Balanced)")
        fig5, ax5 = plt.subplots()
        pd.Series([1, 1], index=['No Purchase', 'Purchase']).plot.pie(
            autopct='50.0%%', colors=['#EF5350', '#66BB6A'], ax=ax5)
        ax5.set_ylabel("")
        st.pyplot(fig5)
        plt.close(fig5)

# ── Tab 3: Model ────────────────────────────────────────────────────────────
with tab3:
    st.header("MLP Model Architecture")
    arch = {
        "Layer": ["Input Layer", "Hidden Layer 1", "Hidden Layer 2", "Hidden Layer 3", "Output Layer"],
        "Neurons": [len(feat_cols), 128, 64, 32, 1],
        "Activation": ["—", "ReLU", "ReLU", "ReLU", "Sigmoid (binary)"],
        "Purpose": ["Raw features", "Complex pattern extraction", "Feature abstraction",
                    "High-level features", "Purchase probability"]
    }
    st.table(pd.DataFrame(arch))

    params = {
        "Parameter": ["hidden_layer_sizes", "activation", "solver", "alpha",
                      "early_stopping", "learning_rate", "max_iter"],
        "Value": ["(128, 64, 32)", "relu", "adam", "0.0001", "True", "adaptive", "300"],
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

# ── Tab 4: Prediction ───────────────────────────────────────────────────────
with tab4:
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
            month_sel = st.selectbox("Month", ['Feb', 'Mar', 'May', 'June', 'Jul',
                                                'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
            visitor = st.selectbox("Visitor Type", ['Returning_Visitor', 'New_Visitor', 'Other'])
            os_sel = st.selectbox("Operating System (1-8)", list(range(1, 9)), index=1)
            browser = st.selectbox("Browser (1-13)", list(range(1, 14)), index=1)
            region = st.selectbox("Region (1-9)", list(range(1, 10)), index=0)
            traffic = st.selectbox("Traffic Type (1-20)", list(range(1, 21)), index=1)

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        month_map2 = {'Feb': 2, 'Mar': 3, 'May': 5, 'June': 6, 'Jul': 7,
                      'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
        visitor_map = {'New_Visitor': 0, 'Other': 1, 'Returning_Visitor': 2}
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

# ── Tab 5: Metrics ──────────────────────────────────────────────────────────
with tab5:
    st.header("Model Evaluation Metrics")

    # ── Recompute predictions on test data for live metrics ──────────────────
    @st.cache_data
    def compute_metrics():
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.model_selection import train_test_split
        from imblearn.over_sampling import SMOTE

        df = pd.read_csv("dataset/online_shoppers_intention.csv")
        df_clean = df.drop_duplicates().dropna().copy()

        month_map = {'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'June': 6,
                     'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
        df_clean['Month'] = df_clean['Month'].map(month_map)

        le = LabelEncoder()
        df_clean['VisitorType'] = le.fit_transform(df_clean['VisitorType'])
        df_clean['Weekend'] = df_clean['Weekend'].astype(int)
        df_clean['Revenue'] = df_clean['Revenue'].astype(int)

        X = df_clean.drop('Revenue', axis=1)
        y = df_clean['Revenue']

        sc = pickle.load(open("saved_model/scaler.pkl", "rb"))
        X_scaled = sc.transform(X)

        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_scaled, y)

        X_train, X_test, y_train, y_test = train_test_split(
            X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

        mdl = pickle.load(open("saved_model/mlp_model.pkl", "rb"))
        y_pred = mdl.predict(X_test)
        y_prob = mdl.predict_proba(X_test)[:, 1]

        return y_test, y_pred, y_prob, mdl

    y_test, y_pred, y_prob, mdl = compute_metrics()

    # ── Scalar Metric Cards ──────────────────────────────────────────────────
    st.subheader("📋 Classification Metrics")
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_prob)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",  f"{acc*100:.2f}%")
    m2.metric("Precision", f"{prec*100:.2f}%")
    m3.metric("Recall",    f"{rec*100:.2f}%")
    m4.metric("F1 Score",  f"{f1*100:.2f}%")
    m5.metric("ROC-AUC",   f"{auc:.4f}")

    # ── Classification Report ────────────────────────────────────────────────
    st.subheader("📄 Classification Report")
    report_dict = classification_report(
        y_test, y_pred,
        target_names=['No Purchase', 'Purchase'],
        output_dict=True
    )
    report_df = pd.DataFrame(report_dict).T
    st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)

    st.markdown("---")

    # ── Confusion Matrix ─────────────────────────────────────────────────────
    st.subheader("🔢 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(4, 3.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=['No Purchase', 'Purchase'])
    disp.plot(ax=ax_cm, colorbar=False, cmap='Blues')
    ax_cm.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
    plt.tight_layout()
    col_cm, _ = st.columns([1, 1])
    with col_cm:
        st.pyplot(fig_cm)
    plt.close(fig_cm)

    st.markdown("---")

    # ── ROC Curve ────────────────────────────────────────────────────────────
    st.subheader("📈 ROC-AUC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
    ax_roc.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC Curve (AUC = {auc:.3f})')
    ax_roc.plot([0, 1], [0, 1], color='navy', lw=1.5,
                linestyle='--', label='Random Classifier')
    ax_roc.fill_between(fpr, tpr, alpha=0.1, color='darkorange')
    ax_roc.set_xlabel('False Positive Rate')
    ax_roc.set_ylabel('True Positive Rate')
    ax_roc.set_title('ROC-AUC Curve', fontsize=13, fontweight='bold')
    ax_roc.legend(loc='lower right')
    ax_roc.grid(True, alpha=0.3)
    plt.tight_layout()
    col_roc, _ = st.columns([1, 1])
    with col_roc:
        st.pyplot(fig_roc)
    plt.close(fig_roc)

    st.markdown("---")

    # ── Feature Importance ───────────────────────────────────────────────────
    st.subheader("🔑 Feature Importance")
    st.image("feature_importance.png")