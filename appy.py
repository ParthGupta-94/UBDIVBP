
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

st.set_page_config(page_title="Universal Bank - Personal Loan Propensity", layout="wide")

st.title("Universal Bank • Personal Loan Propensity Dashboard")

# -----------------------------
# Helpers
# -----------------------------
@st.cache_data
def load_data(default_path="UniversalBank.csv"):
    try:
        df = pd.read_csv(default_path)
        return df
    except Exception as e:
        st.warning("Default dataset not found. Please upload a dataset in the 'Score New Data' tab or use 'Modeling' tab with your uploaded data.")
        return None

def get_features_target(df):
    target_col = "Personal Loan"
    X = df.drop(columns=["ID", target_col], errors="ignore")
    y = df[target_col]
    return X, y

@st.cache_resource
def train_models(df):
    """Train 3 models with 5-fold CV on compact grids. Returns best models and metrics."""
    X, y = get_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Decision Tree": (DecisionTreeClassifier(random_state=42), {
            "max_depth": [None, 6, 10],
            "min_samples_leaf": [1, 2, 5]
        }),
        "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=1), {
            "n_estimators": [200],
            "max_depth": [None, 10],
            "min_samples_leaf": [1, 2]
        }),
        "Gradient Boosted Tree": (GradientBoostingClassifier(random_state=42), {
            "n_estimators": [150],
            "learning_rate": [0.1],
            "max_depth": [2, 3],
            "min_samples_leaf": [1, 2]
        }),
    }

    best_models = {}
    rows = []

    for name, (est, grid) in models.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=1, verbose=0)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        best_models[name] = best

        yhat_train = best.predict(X_train)
        yhat_test  = best.predict(X_test)
        if hasattr(best, "predict_proba"):
            yproba_train = best.predict_proba(X_train)[:, 1]
            yproba_test  = best.predict_proba(X_test)[:, 1]
        else:
            yproba_train = best.decision_function(X_train)
            yproba_test  = best.decision_function(X_test)

        row = {
            "Algorithm": name,
            "Training Accuracy": accuracy_score(y_train, yhat_train),
            "Testing Accuracy": accuracy_score(y_test, yhat_test),
            "Precision": precision_score(y_test, yhat_test, zero_division=0),
            "Recall": recall_score(y_test, yhat_test, zero_division=0),
            "F1 Score": f1_score(y_test, yhat_test, zero_division=0),
            "AUC": roc_auc_score(y_test, yproba_test),
            "Best Params (5-fold CV)": str(gs.best_params_)
        }
        rows.append(row)

    metrics_df = pd.DataFrame(rows).set_index("Algorithm")
    return best_models, metrics_df, (X_train, X_test, y_train, y_test)

def plot_roc_all(models, X_test, y_test):
    fig = plt.figure()
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for i, (name, model) in enumerate(models.items()):
        if hasattr(model, "predict_proba"):
            yproba = model.predict_proba(X_test)[:, 1]
        else:
            yproba = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, yproba)
        auc = roc_auc_score(y_test, yproba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=colors[i], linewidth=2)
    plt.plot([0,1], [0,1], linestyle="--", color="gray")
    plt.title("ROC Curves (Test Set)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    st.pyplot(fig, clear_figure=True)

def plot_confusions(models, X_train, X_test, y_train, y_test):
    cmaps = ["Blues", "Oranges", "Greens"]
    for i, (name, model) in enumerate(models.items()):
        # Train
        fig_tr = plt.figure()
        yhat_tr = model.predict(X_train)
        ConfusionMatrixDisplay.from_predictions(y_train, yhat_tr, cmap=cmaps[i])
        plt.title(f"{name} - Confusion Matrix (Train)")
        st.pyplot(fig_tr, clear_figure=True)

        # Test
        fig_te = plt.figure()
        yhat_te = model.predict(X_test)
        ConfusionMatrixDisplay.from_predictions(y_test, yhat_te, cmap=cmaps[i])
        plt.title(f"{name} - Confusion Matrix (Test)")
        st.pyplot(fig_te, clear_figure=True)

def plot_feature_importances(models, feature_names):
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            fig = plt.figure()
            imps = model.feature_importances_
            idx = np.argsort(imps)[::-1]
            feats = np.array(feature_names)[idx]
            vals = imps[idx]
            plt.barh(feats, vals)
            plt.gca().invert_yaxis()
            plt.title(f"Feature Importance - {name}")
            plt.xlabel("Importance")
            st.pyplot(fig, clear_figure=True)

# -----------------------------
# Load baseline data
# -----------------------------
df_default = load_data()

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs([
    "📊 Insights (5 complex charts)",
    "🤖 Modeling (3 algorithms + metrics)",
    "🆕 Score New Data (Upload & Predict)"
])

with tab1:
    st.subheader("Customer Insights for Action (5 Charts)")

    if df_default is None:
        st.info("Upload data in the 'Score New Data' tab to explore insights here too.")
    else:
        df = df_default.copy()
        st.caption("Using default dataset: UniversalBank.csv")

        # 1) Class balance
        st.markdown("**1) Class Balance (Personal Loan acceptance)**")
        fig1 = plt.figure()
        counts = df["Personal Loan"].value_counts().sort_index()
        plt.bar(["No (0)", "Yes (1)"], counts.values)
        plt.title("Loan Acceptance Counts")
        plt.xlabel("Personal Loan")
        plt.ylabel("Count")
        st.pyplot(fig1, clear_figure=True)

        # 2) Acceptance rate by Income Decile vs Education (Heatmap)
        st.markdown("**2) Acceptance Rate Heatmap — Income Decile × Education**")
        tmp = df.copy()
        tmp["IncomeDecile"] = pd.qcut(tmp["Income"].rank(method="first"), 10, labels=False)
        heat = tmp.pivot_table(values="Personal Loan", index="IncomeDecile", columns="Education", aggfunc="mean")
        fig2 = plt.figure()
        plt.imshow(heat, aspect="auto")
        plt.colorbar(label="Acceptance Rate")
        plt.title("Loan Acceptance Rate by Income Decile & Education")
        plt.xlabel("Education (1=UG, 2=Grad, 3=Adv)")
        plt.ylabel("Income Decile (0=Lowest, 9=Highest)")
        st.pyplot(fig2, clear_figure=True)
        st.caption("Action hint: Identify high-response pockets (e.g., top income deciles with Edu=2/3) for premium PL offers; tailor rates/limits accordingly.")

        # 3) CCAvg vs Income scatter colored by Loan
        st.markdown("**3) CCAvg vs Income (Segment by behavior)**")
        fig3 = plt.figure()
        mask1 = df["Personal Loan"] == 1
        mask0 = df["Personal Loan"] == 0
        plt.scatter(df.loc[mask0, "Income"], df.loc[mask0, "CCAvg"], alpha=0.5, label="Loan=0")
        plt.scatter(df.loc[mask1, "Income"], df.loc[mask1, "CCAvg"], alpha=0.6, label="Loan=1")
        plt.title("CCAvg vs Income by Loan Acceptance")
        plt.xlabel("Income ($000)")
        plt.ylabel("CCAvg ($000/month)")
        plt.legend()
        st.pyplot(fig3, clear_figure=True)
        st.caption("Action hint: High-income + high-CCAvg clusters are prime for cross-sell with higher credit limits and rate bundling.")

        # 4) Loan rate by Family size & Online usage (grouped bars)
        st.markdown("**4) Loan Rate by Family Size & Online Banking**")
        grp = df.groupby(["Family", "Online"])["Personal Loan"].mean().unstack()
        fig4 = plt.figure()
        idx = np.arange(len(grp.index))
        width = 0.35
        plt.bar(idx - width/2, grp.get(0, pd.Series([0]*len(grp))), width, label="Online=0")
        plt.bar(idx + width/2, grp.get(1, pd.Series([0]*len(grp))), width, label="Online=1")
        plt.xticks(idx, grp.index.astype(str))
        plt.xlabel("Family Size")
        plt.ylabel("Acceptance Rate")
        plt.title("Acceptance Rate by Family & Online Usage")
        plt.legend()
        st.pyplot(fig4, clear_figure=True)
        st.caption("Action hint: Target online-active families with tailored digital journeys; offline families may need branch-led nudges.")

        # 5) Age distribution overlaid by class
        st.markdown("**5) Age Distribution by Loan Class**")
        fig5 = plt.figure()
        plt.hist(df.loc[df["Personal Loan"]==0, "Age"], bins=25, alpha=0.6, label="Loan=0")
        plt.hist(df.loc[df["Personal Loan"]==1, "Age"], bins=25, alpha=0.6, label="Loan=1")
        plt.title("Age Distribution by Loan Class")
        plt.xlabel("Age")
        plt.ylabel("Frequency")
        plt.legend()
        st.pyplot(fig5, clear_figure=True)
        st.caption("Action hint: Younger vs older skews suggest distinct messaging (career-starter loans vs. balance-transfer consolidation).")

with tab2:
    st.subheader("Train & Evaluate Models (5-fold CV)")

    if df_default is None:
        st.info("Upload a dataset in the 'Score New Data' tab first, then come back.")
    else:
        with st.expander("Show preview of training data"):
            st.dataframe(df_default.head())

        if st.button("Run 3 Models (Decision Tree, Random Forest, Gradient Boosted Tree)"):
            with st.spinner("Training models with 5-fold CV..."):
                models, metrics_df, splits = train_models(df_default)
            st.success("Training complete. Best estimators selected via CV.")

            st.markdown("### Metrics Table")
            st.dataframe(metrics_df.style.format("{:.4f}"))

            X_train, X_test, y_train, y_test = splits

            st.markdown("### ROC Curves (All Models)")
            plot_roc_all(models, X_test, y_test)

            st.markdown("### Confusion Matrices (Train & Test)")
            plot_confusions(models, X_train, X_test, y_train, y_test)

            st.markdown("### Feature Importances")
            plot_feature_importances(models, df_default.drop(columns=["ID", "Personal Loan"], errors="ignore").columns)

            # Bonus: Propensity deciles chart for the best AUC model
            st.markdown("### Bonus: Propensity Deciles Lift (Best Model)")
            aucs = {}
            for name, model in models.items():
                if hasattr(model, "predict_proba"):
                    yproba = model.predict_proba(X_test)[:,1]
                else:
                    yproba = model.decision_function(X_test)
                aucs[name] = roc_auc_score(y_test, yproba)
            best_name = max(aucs, key=aucs.get)
            best_model = models[best_name]
            if hasattr(best_model, "predict_proba"):
                preds = best_model.predict_proba(X_test)[:,1]
            else:
                preds = best_model.decision_function(X_test)

            df_lift = pd.DataFrame({"proba": preds, "y": y_test.values})
            df_lift["decile"] = pd.qcut(df_lift["proba"].rank(method="first"), 10, labels=False) + 1
            lift = df_lift.groupby("decile")["y"].mean().sort_index(ascending=False)
            fig_lift = plt.figure()
            plt.bar(lift.index.astype(str), lift.values)
            plt.title(f"Average Response by Propensity Decile (Test) — {best_name}")
            plt.xlabel("Decile (10=Top)")
            plt.ylabel("Avg Response Rate")
            st.pyplot(fig_lift, clear_figure=True)

with tab3:
    st.subheader("Upload New Data & Predict")

    uploaded = st.file_uploader("Upload CSV with same schema (ID + features; 'Personal Loan' optional)", type=["csv"])
    model_choice = st.selectbox("Choose model for scoring", ["Random Forest", "Gradient Boosted Tree", "Decision Tree"])
    run_scoring = st.button("Train on Default Data & Score Uploaded File")

    if run_scoring:
        if uploaded is None:
            st.warning("Please upload a CSV file to score.")
        else:
            if df_default is None:
                st.error("No default training data available. Upload a labeled dataset first.")
            else:
                with st.spinner("Training base models on default data..."):
                    models, metrics_df, splits = train_models(df_default)
                st.success("Training complete.")

                new_df = pd.read_csv(uploaded)
                X_new = new_df.drop(columns=["ID", "Personal Loan"], errors="ignore")

                model = models[model_choice]
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_new)[:, 1]
                else:
                    proba = model.decision_function(X_new)

                preds = (proba >= 0.5).astype(int)

                out = new_df.copy()
                out["Predicted_Prob"] = proba
                out["Predicted_Personal Loan"] = preds

                st.markdown("### Scored Preview")
                st.dataframe(out.head())

                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Scored CSV",
                    data=csv,
                    file_name="scored_personal_loan.csv",
                    mime="text/csv"
                )

st.caption("Tip: Keep package versions unspecified in requirements.txt as requested to minimize Streamlit version conflicts.")
