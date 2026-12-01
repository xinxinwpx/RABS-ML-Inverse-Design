# ============================================================
# Regression model comparison
# Random Forest / XGBoost / GBDT / MLP
#
# Outputs:
#   1. Model_Performance.xlsx
#   2. Prediction_Data_for_Plots.xlsx
#   3. MLP_Prediction.png / .pdf / .pgf
#   4. XGBoost_Prediction.png / .pdf / .pgf
#   5. GBDT_Prediction.png / .pdf / .pgf
#   6. RF_Prediction.png / .pdf / .pgf
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from xgboost import XGBRegressor


# ============================================================
# 1. Basic settings
# ============================================================

FILE_PATH = "Yield strength data.xlsx"
SHEET_NAME = 0

TEST_SIZE = 0.20
RANDOM_STATE = 42

N_ITER = 50
CV = 5
N_JOBS = 1


# ============================================================
# 2. Plot settings
# ============================================================

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 16

plt.rcParams["axes.linewidth"] = 1.5

plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"

plt.rcParams["xtick.major.width"] = 1.3
plt.rcParams["ytick.major.width"] = 1.3

plt.rcParams["xtick.minor.width"] = 1.0
plt.rcParams["ytick.minor.width"] = 1.0

plt.rcParams["xtick.major.size"] = 6
plt.rcParams["ytick.major.size"] = 6

plt.rcParams["xtick.minor.size"] = 3
plt.rcParams["ytick.minor.size"] = 3


MODEL_COLORS = {

    "MLP": "#249AB5",

    "XGBoost": "#217A3C",

    "GBDT": "#18A9D5",

    "RF": "#8A0D83"

}


# ============================================================
# 3. Read dataset
# ============================================================

df = pd.read_excel(
    FILE_PATH,
    sheet_name=SHEET_NAME
)

print("=" * 70)
print("Dataset loaded")
print("=" * 70)

print(f"Data shape        : {df.shape}")
print(f"Number of samples : {df.shape[0]}")
print(f"Number of columns : {df.shape[1]}")

print("\nColumns:")

for i, col in enumerate(
    df.columns,
    start=1
):

    print(
        f"{i:>3}: {col}"
    )


# ============================================================
# 4. Define X and y
# ============================================================

X = df.iloc[:, :-1].copy()

y = df.iloc[:, -1].copy()

target_name = df.columns[-1]


# Convert all data to numeric

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

y = pd.to_numeric(
    y,
    errors="coerce"
)


# Remove rows with missing target

valid_rows = y.notna()

X = X.loc[
    valid_rows
].reset_index(
    drop=True
)

y = y.loc[
    valid_rows
].reset_index(
    drop=True
)


print("\n" + "=" * 70)
print("Data information")
print("=" * 70)

print(
    f"Target variable: {target_name}"
)

print(
    f"Number of input features: {X.shape[1]}"
)

print(
    f"Number of samples: {X.shape[0]}"
)


# ============================================================
# 5. Train-test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE

)


print("\n" + "=" * 70)
print("Train-test split")
print("=" * 70)

print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)


# ============================================================
# 6. Random Forest
# ============================================================

rf_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "model",

        RandomForestRegressor(

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS

        )
    )

])


rf_params = {

    "model__n_estimators": [
        200,
        400,
        600,
        800,
        1000
    ],

    "model__max_depth": [
        None,
        5,
        10,
        15,
        20,
        30
    ],

    "model__min_samples_split": [
        2,
        4,
        6,
        8,
        10
    ],

    "model__min_samples_leaf": [
        1,
        2,
        3,
        4,
        5
    ],

    "model__max_features": [
        "sqrt",
        "log2",
        0.5,
        0.7,
        1.0
    ]

}


# ============================================================
# 7. XGBoost
# ============================================================

xgb_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "model",

        XGBRegressor(

            objective="reg:squarederror",

            random_state=RANDOM_STATE,

            n_jobs=N_JOBS,

            tree_method="hist"

        )
    )

])


xgb_params = {

    "model__n_estimators": [
        200,
        400,
        600,
        800,
        1000
    ],

    "model__max_depth": [
        2,
        3,
        4,
        5,
        6,
        8
    ],

    "model__learning_rate": [
        0.01,
        0.03,
        0.05,
        0.08,
        0.10,
        0.15
    ],

    "model__subsample": [
        0.6,
        0.7,
        0.8,
        0.9,
        1.0
    ],

    "model__colsample_bytree": [
        0.6,
        0.7,
        0.8,
        0.9,
        1.0
    ],

    "model__min_child_weight": [
        1,
        2,
        3,
        5,
        7
    ],

    "model__reg_alpha": [
        0,
        0.001,
        0.01,
        0.1,
        1
    ],

    "model__reg_lambda": [
        0.1,
        1,
        5,
        10
    ]

}


# ============================================================
# 8. GBDT
# ============================================================

gbdt_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "model",

        GradientBoostingRegressor(
            random_state=RANDOM_STATE
        )
    )

])


gbdt_params = {

    "model__n_estimators": [
        100,
        200,
        400,
        600,
        800,
        1000
    ],

    "model__learning_rate": [
        0.01,
        0.03,
        0.05,
        0.08,
        0.10,
        0.15
    ],

    "model__max_depth": [
        2,
        3,
        4,
        5,
        6
    ],

    "model__min_samples_split": [
        2,
        4,
        6,
        8,
        10
    ],

    "model__min_samples_leaf": [
        1,
        2,
        3,
        4,
        5
    ],

    "model__subsample": [
        0.6,
        0.7,
        0.8,
        0.9,
        1.0
    ],

    "model__max_features": [
        None,
        "sqrt",
        "log2"
    ]

}


# ============================================================
# 9. MLP
# ============================================================

mlp_pipeline = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "scaler",

        StandardScaler()
    ),

    (
        "model",

        MLPRegressor(

            random_state=RANDOM_STATE,

            max_iter=5000,

            early_stopping=True,

            validation_fraction=0.15,

            n_iter_no_change=100

        )
    )

])


mlp_params = {

    "model__hidden_layer_sizes": [

        (32,),

        (64,),

        (128,),

        (64, 32),

        (128, 64),

        (128, 64, 32),

        (256, 128),

        (256, 128, 64)

    ],

    "model__activation": [
        "relu",
        "tanh"
    ],

    "model__solver": [
        "adam"
    ],

    "model__alpha": [
        0.00001,
        0.0001,
        0.001,
        0.01,
        0.1
    ],

    "model__learning_rate_init": [
        0.0001,
        0.0003,
        0.001,
        0.003,
        0.01
    ],

    "model__batch_size": [
        16,
        32,
        64
    ]

}


# ============================================================
# 10. Store models
# ============================================================

models = {

    "MLP": {

        "pipeline": mlp_pipeline,

        "params": mlp_params

    },

    "XGBoost": {

        "pipeline": xgb_pipeline,

        "params": xgb_params

    },

    "GBDT": {

        "pipeline": gbdt_pipeline,

        "params": gbdt_params

    },

    "RF": {

        "pipeline": rf_pipeline,

        "params": rf_params

    }

}


# ============================================================
# 11. Hyperparameter optimisation
# ============================================================

results = []

best_models = {}

predictions = {}


for model_name, model_info in models.items():

    print("\n")
    print("=" * 70)
    print(f"Training model: {model_name}")
    print("=" * 70)


    search = RandomizedSearchCV(

        estimator=model_info[
            "pipeline"
        ],

        param_distributions=model_info[
            "params"
        ],

        n_iter=N_ITER,

        scoring="r2",

        cv=CV,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS,

        verbose=1,

        refit=True,

        return_train_score=True

    )


    search.fit(

        X_train,

        y_train

    )


    best_model = search.best_estimator_

    best_models[
        model_name
    ] = best_model


    # ========================================================
    # Predictions
    # ========================================================

    y_train_pred = best_model.predict(
        X_train
    )

    y_test_pred = best_model.predict(
        X_test
    )


    predictions[
        model_name
    ] = {

        "train": y_train_pred,

        "test": y_test_pred

    }


    # ========================================================
    # Metrics
    # ========================================================

    train_r2 = r2_score(

        y_train,

        y_train_pred

    )


    test_r2 = r2_score(

        y_test,

        y_test_pred

    )


    train_rmse = np.sqrt(

        mean_squared_error(

            y_train,

            y_train_pred

        )

    )


    test_rmse = np.sqrt(

        mean_squared_error(

            y_test,

            y_test_pred

        )

    )


    train_mae = mean_absolute_error(

        y_train,

        y_train_pred

    )


    test_mae = mean_absolute_error(

        y_test,

        y_test_pred

    )


    print("\nBest parameters:")

    for key, value in search.best_params_.items():

        clean_key = key.replace(

            "model__",

            ""

        )

        print(

            f"{clean_key}: {value}"

        )


    print("\nPerformance:")

    print(
        f"Train R2   = {train_r2:.4f}"
    )

    print(
        f"Test R2    = {test_r2:.4f}"
    )

    print(
        f"CV R2      = {search.best_score_:.4f}"
    )

    print(
        f"Train RMSE = {train_rmse:.4f}"
    )

    print(
        f"Test RMSE  = {test_rmse:.4f}"
    )

    print(
        f"Train MAE  = {train_mae:.4f}"
    )

    print(
        f"Test MAE   = {test_mae:.4f}"
    )


    results.append({

        "Model":
            model_name,

        "Train R2":
            train_r2,

        "Test R2":
            test_r2,

        "CV R2":
            search.best_score_,

        "Train RMSE":
            train_rmse,

        "Test RMSE":
            test_rmse,

        "Train MAE":
            train_mae,

        "Test MAE":
            test_mae,

        "Best Parameters":
            str(
                search.best_params_
            )

    })


# ============================================================
# 12. Model performance summary
# ============================================================

results_df = pd.DataFrame(
    results
)


results_df = results_df.sort_values(

    by="Test R2",

    ascending=False

)


print("\n")
print("=" * 70)
print("Final model comparison")
print("=" * 70)


print(

    results_df[

        [

            "Model",

            "Train R2",

            "Test R2",

            "CV R2",

            "Train RMSE",

            "Test RMSE",

            "Train MAE",

            "Test MAE"

        ]

    ].round(4)

)


results_df.to_excel(

    "Model_Performance ys.xlsx",

    index=False

)


# ============================================================
# 13. Save data used for plots
# ============================================================

plot_excel_file = (
    "Prediction_Data_for_Plots YS.xlsx"
)


with pd.ExcelWriter(
    plot_excel_file
) as writer:


    for model_name in models.keys():


        actual = np.asarray(
            y_test
        )


        predicted = np.asarray(

            predictions[
                model_name
            ]["test"]

        )


        plot_df = pd.DataFrame({

            "Actual":
                actual,

            "Predicted":
                predicted

        })


        plot_df.to_excel(

            writer,

            sheet_name=model_name,

            index=False

        )


print(
    f"\nPlotting data saved to: "
    f"{plot_excel_file}"
)


# ============================================================
# 14. Publication-quality plots
# ============================================================

for model_name in models.keys():


    # ========================================================
    # Test-set data
    # ========================================================

    actual = np.asarray(

        y_test,

        dtype=float

    )


    predicted = np.asarray(

        predictions[
            model_name
        ]["test"],

        dtype=float

    )


    # ========================================================
    # Metrics
    # ========================================================

    r2 = r2_score(

        actual,

        predicted

    )


    rmse = np.sqrt(

        mean_squared_error(

            actual,

            predicted

        )

    )


    mae = mean_absolute_error(

        actual,

        predicted

    )


    # ========================================================
    # Unified x/y range
    # ========================================================

    all_values = np.concatenate(

        [

            actual,

            predicted

        ]

    )


    minimum = np.nanmin(
        all_values
    )


    maximum = np.nanmax(
        all_values
    )


    data_range = (

        maximum

        -

        minimum

    )


    if data_range == 0:

        margin = 1.0

    else:

        margin = (

            data_range

            *

            0.05

        )


    lower = minimum - margin

    upper = maximum + margin


    # ========================================================
    # Create figure
    # ========================================================

    fig, ax = plt.subplots(

        figsize=(6.2, 6.2),

        dpi=150

    )


    # ========================================================
    # Scatter points
    # ========================================================

    ax.scatter(

        actual,

        predicted,

        s=42,

        color=MODEL_COLORS[
            model_name
        ],

        edgecolors="none",

        alpha=0.90,

        zorder=3

    )


    # ========================================================
    # Ideal prediction line
    # ========================================================

    ax.plot(

        [
            lower,
            upper
        ],

        [
            lower,
            upper
        ],

        linestyle="--",

        color="red",

        linewidth=1.8,

        zorder=2

    )


    # ========================================================
    # Axis range
    # ========================================================

    ax.set_xlim(

        lower,

        upper

    )


    ax.set_ylim(

        lower,

        upper

    )


    ax.set_aspect(

        "equal",

        adjustable="box"

    )


    # ========================================================
    # Axis labels
    # ========================================================

    ax.set_xlabel(

        f"Actual {target_name}",

        fontsize=17,

        fontweight="bold",

        labelpad=10

    )


    ax.set_ylabel(

        f"Prediction of {target_name}",

        fontsize=17,

        fontweight="bold",

        labelpad=10

    )


    # ========================================================
    # Minor ticks
    # ========================================================

    ax.xaxis.set_minor_locator(

        AutoMinorLocator(2)

    )


    ax.yaxis.set_minor_locator(

        AutoMinorLocator(2)

    )


    # ========================================================
    # Tick formatting
    # ========================================================

    ax.tick_params(

        axis="both",

        which="major",

        direction="in",

        length=6,

        width=1.3,

        labelsize=14

    )


    ax.tick_params(

        axis="both",

        which="minor",

        direction="in",

        length=3,

        width=0.9

    )


    for label in ax.get_xticklabels():

        label.set_fontweight(
            "bold"
        )


    for label in ax.get_yticklabels():

        label.set_fontweight(
            "bold"
        )


    # ========================================================
    # Grid
    # ========================================================

    ax.grid(

        True,

        which="major",

        linestyle="-",

        linewidth=0.70,

        color="gray",

        alpha=0.45,

        zorder=0

    )


    ax.grid(

        True,

        which="minor",

        linestyle="-",

        linewidth=0.40,

        color="gray",

        alpha=0.22,

        zorder=0

    )


    # ========================================================
    # Border
    # ========================================================

    for spine in ax.spines.values():

        spine.set_visible(
            True
        )

        spine.set_linewidth(
            1.5
        )

        spine.set_color(
            "black"
        )


    # ========================================================
    # Performance information
    # ========================================================

    info_text = (

        f"{model_name}\n"

        f"RMSE: {rmse:.2f}\n"

        f"MAE: {mae:.2f}\n"

        f"R$^2$: {r2:.2f}"

    )


    ax.text(

        0.04,

        0.96,

        info_text,

        transform=ax.transAxes,

        fontsize=16,

        fontweight="bold",

        va="top",

        ha="left",

        linespacing=1.25

    )


    plt.tight_layout()


    # ========================================================
    # Save PNG
    # ========================================================

    png_name = (

        f"{model_name}_Prediction.png"

    )


    plt.savefig(

        png_name,

        dpi=600,

        bbox_inches="tight",

        facecolor="white"

    )


    # ========================================================
    # Save PDF
    # ========================================================

    pdf_name = (

        f"{model_name}_Prediction.pdf"

    )


    plt.savefig(

        pdf_name,

        bbox_inches="tight",

        facecolor="white"

    )


    # ========================================================
    # Save PGF
    # ========================================================

    pgf_name = (

        f"{model_name}_Prediction.pgf"

    )


    try:

        plt.savefig(

            pgf_name,

            bbox_inches="tight"

        )

        print(

            f"PGF saved: {pgf_name}"

        )


    except Exception as e:

        print(
            f"Warning: PGF export failed "
            f"for {model_name}."
        )

        print(
            "PGF requires a working LaTeX "
            "installation."
        )

        print(
            f"Reason: {e}"
        )


    plt.close(
        fig
    )


    print(
        f"Saved: {png_name}"
    )

    print(
        f"Saved: {pdf_name}"
    )


# ============================================================
# 15. Final output
# ============================================================

print("\n")
print("=" * 70)
print("Analysis completed")
print("=" * 70)


print("\nGenerated files:")

print(
    "Model_Performance.xlsx"
)

print(
    "Prediction_Data_for_Plots.xlsx"
)

print(
    "MLP_Prediction.png"
)

print(
    "MLP_Prediction.pdf"
)

print(
    "MLP_Prediction.pgf"
)

print(
    "XGBoost_Prediction.png"
)

print(
    "XGBoost_Prediction.pdf"
)

print(
    "XGBoost_Prediction.pgf"
)

print(
    "GBDT_Prediction.png"
)

print(
    "GBDT_Prediction.pdf"
)

print(
    "GBDT_Prediction.pgf"
)

print(
    "RF_Prediction.png"
)

print(
    "RF_Prediction.pdf"
)

print(
    "RF_Prediction.pgf"
)
