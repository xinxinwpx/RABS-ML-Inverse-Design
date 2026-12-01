import random
import secrets
from pathlib import Path
import os
import tempfile

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openpyxl import load_workbook
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    train_test_split,
)



# Runtime configuration

MODEL_RANDOM_SEED = 42

# Isolate process-backed temporary resources from locale-dependent paths.
JOBLIB_TEMP_FOLDER = Path("D:/joblib_temp")
JOBLIB_TEMP_FOLDER.mkdir(parents=True, exist_ok=True)

os.environ["JOBLIB_TEMP_FOLDER"] = str(JOBLIB_TEMP_FOLDER)
os.environ["TMP"] = str(JOBLIB_TEMP_FOLDER)
os.environ["TEMP"] = str(JOBLIB_TEMP_FOLDER)
tempfile.tempdir = str(JOBLIB_TEMP_FOLDER)
RUN_RANDOM_SEED = secrets.randbelow(2_147_483_647)

random.seed(RUN_RANDOM_SEED)
np.random.seed(RUN_RANDOM_SEED)

CREEP_FILE = "creep.xlsx"
YIELD_FILE = "yield strength.xlsx"

OUTPUT_EXCEL = "alloys_compositions.xlsx"
OUTPUT_LOSS_FIGURE = "total_loss.png"

NUMBER_OF_ALLOYS = 10

# Independent stochastic model selection for both surrogate estimators.
# Search budget; computational cost scales approximately linearly.
HYPERPARAMETER_SEARCH_ITERATIONS = 40
CROSS_VALIDATION_FOLDS = 5

# Serial execution avoids path-encoding failures in Windows process backends.
# Parallelism is intentionally disabled.



# Design-space constraints

CREEP_TEMPERATURE = 650.0
STRESS_LOW = 70.0
STRESS_HIGH = 140.0

REFERENCE_SLOPE = -0.17120
REFERENCE_INTERCEPT = 2.37399

YIELD_MINIMUM = 650.0
YIELD_MAXIMUM = 1000.0



# Chemistry domain

FIXED_COMPOSITIONS = {
    "P": 0.0,
    "S": 0.0,
    "N": 0.0,
    "Nb": 0.0,
}

CHEMICAL_UPPER_LIMITS = {
    "Si": 0.044,
    "Mn": 0.8,
    "Ni": 0.0044,
    "Mo": 0.0044,
    "Co": 0.0044,
    "Cu": 0.0044,
    "Ti": 0.009,
    "Al": 0.009,
}

SPECIAL_BOUNDS = {
    "C": (0.09, 0.20),
    "W": (0.80, 1.90),
    "V": (0.15, 0.35),
    "Ta": (0.05, 0.22),
}

DISPLAY_COMPOSITION_COLUMNS = [
    "C",
    "Si",
    "Mn",
    "Ni",
    "Mo",
    "Cr",
    "W",
    "V",
    "Co",
    "Ta",
    "Cu",
    "Al",
]

DIVERSITY_COLUMNS = [
    "C",
    "Mn",
    "Cr",
    "W",
    "V",
    "Ta",
]

ELEMENT_DIFFERENCE_THRESHOLDS = {
    "C": 0.015,
    "Mn": 0.08,
    "Cr": 0.40,
    "W": 0.12,
    "V": 0.035,
    "Ta": 0.025,
}

MINIMUM_DIFFERENT_ELEMENTS = 2

INITIAL_MINIMUM_DISTANCE = 0.10
MINIMUM_ALLOWED_DISTANCE = 0.04
DISTANCE_REDUCTION_STEP = 0.01



# Functional-distance constraints

CURVE_COMPARISON_TIMES = np.array(
    [10, 30, 100, 300, 1000, 3000, 10000, 30000],
    dtype=float,
)

MINIMUM_CURVE_DISTANCE = 0.025



# Evolutionary search controls

POPULATION_SIZE = 160
GENERATIONS = 100
ELITE_SIZE = 6
MUTATION_RATE = 0.10

EARLY_STOPPING_PATIENCE = 25
MINIMUM_FITNESS_IMPROVEMENT = 1e-5
MAX_RESTARTS_PER_DISTANCE = 2

BASE_OBJECTIVE_WEIGHTS = [
    (0.40, 0.25, 0.20, 0.15),
    (0.35, 0.30, 0.20, 0.15),
    (0.35, 0.25, 0.25, 0.15),
    (0.30, 0.30, 0.25, 0.15),
    (0.30, 0.25, 0.30, 0.15),
    (0.25, 0.30, 0.30, 0.15),
    (0.30, 0.20, 0.30, 0.20),
    (0.25, 0.20, 0.40, 0.15),
    (0.20, 0.25, 0.40, 0.15),
    (0.25, 0.20, 0.35, 0.20),
]



# Data ingestion and surrogate construction

def load_dataset(file_name):
    path = Path(file_name)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_name}")

    data = pd.read_excel(path)
    data = data.dropna(axis=0, how="all")
    data = data.dropna(axis=1, how="all")
    data.columns = [str(column).strip() for column in data.columns]

    X = data.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data.iloc[:, -1], errors="coerce")

    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=MODEL_RANDOM_SEED,
    )


(
    X_train_creep,
    X_test_creep,
    y_train_creep,
    y_test_creep,
) = load_dataset(CREEP_FILE)

(
    X_train_yield,
    X_test_yield,
    y_train_yield,
    y_test_yield,
) = load_dataset(YIELD_FILE)


for required_column in ["temperature", "stress"]:
    if required_column not in X_train_creep.columns:
        raise ValueError(f"Missing creep feature: {required_column}")



# Creep-surrogate model selection

creep_parameter_distributions = {
    "n_estimators": (100, 150, 200, 300, 400, 500, 700, 900),
    "learning_rate": (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20),
    "max_depth": (2, 3, 4, 5, 6),
    "min_samples_split": (2, 4, 6, 8, 12, 16),
    "min_samples_leaf": (1, 2, 3, 4, 6, 8),
    "subsample": (0.65, 0.75, 0.85, 0.95, 1.00),
    "max_features": (None, "sqrt", "log2", 0.6, 0.8, 1.0),
    "loss": ("squared_error", "huber", "absolute_error"),
}


cross_validation = KFold(
    n_splits=CROSS_VALIDATION_FOLDS,
    shuffle=True,
    random_state=MODEL_RANDOM_SEED,
)


creep_search = RandomizedSearchCV(
    estimator=GradientBoostingRegressor(
        random_state=MODEL_RANDOM_SEED,
    ),
    param_distributions=creep_parameter_distributions,
    n_iter=HYPERPARAMETER_SEARCH_ITERATIONS,
    scoring="neg_root_mean_squared_error",
    cv=cross_validation,
    random_state=MODEL_RANDOM_SEED,
    n_jobs=1,
    refit=True,
    verbose=0,
    return_train_score=False,
)


creep_search.fit(
    X_train_creep,
    y_train_creep,
)


model_creep = creep_search.best_estimator_



# Yield-surrogate model selection

yield_parameter_distributions = {
    "n_estimators": (200, 300, 400, 500, 700, 900, 1200),
    "max_depth": (None, 8, 12, 16, 20, 25, 30, 40),
    "min_samples_split": (2, 4, 6, 8, 12, 16),
    "min_samples_leaf": (1, 2, 3, 4, 6, 8),
    "max_features": (1.0, 0.8, 0.6, "sqrt", "log2"),
    "bootstrap": (True, False),
    "criterion": ("squared_error", "absolute_error", "friedman_mse"),
}


yield_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(
        random_state=MODEL_RANDOM_SEED,
        n_jobs=1,
    ),
    param_distributions=yield_parameter_distributions,
    n_iter=HYPERPARAMETER_SEARCH_ITERATIONS,
    scoring="neg_root_mean_squared_error",
    cv=cross_validation,
    random_state=MODEL_RANDOM_SEED,
    n_jobs=1,
    refit=True,
    verbose=0,
    return_train_score=False,
)


yield_search.fit(
    X_train_yield,
    y_train_yield,
)


model_yield = yield_search.best_estimator_



# Feature topology and admissible bounds

COMPOSITION_COLUMNS = [
    column
    for column in X_train_creep.columns
    if column not in ["temperature", "stress"]
]

missing_yield_columns = [
    column
    for column in X_train_yield.columns
    if column not in COMPOSITION_COLUMNS
]

if missing_yield_columns:
    raise ValueError(
        "Yield-space features absent from the creep feature topology: "
        f"{missing_yield_columns}"
    )

VALID_DISPLAY_COLUMNS = [
    column
    for column in DISPLAY_COMPOSITION_COLUMNS
    if column in COMPOSITION_COLUMNS
]

VALID_DIVERSITY_COLUMNS = [
    column
    for column in DIVERSITY_COLUMNS
    if column in COMPOSITION_COLUMNS
]


def get_element_bounds(element):
    if element in FIXED_COMPOSITIONS:
        value = float(FIXED_COMPOSITIONS[element])
        return value, value

    if element in SPECIAL_BOUNDS:
        return tuple(map(float, SPECIAL_BOUNDS[element]))

    if element in CHEMICAL_UPPER_LIMITS:
        return 0.0, float(CHEMICAL_UPPER_LIMITS[element])

    creep_min = float(X_train_creep[element].min())
    creep_max = float(X_train_creep[element].max())

    if element in X_train_yield.columns:
        yield_min = float(X_train_yield[element].min())
        yield_max = float(X_train_yield[element].max())

        common_min = max(creep_min, yield_min)
        common_max = min(creep_max, yield_max)

        if common_min < common_max:
            return common_min, common_max

    return creep_min, creep_max


ELEMENT_BOUNDS = {
    element: get_element_bounds(element)
    for element in COMPOSITION_COLUMNS
}



# Quantisation map

def round_element_value(value, element):
    two_decimal_elements = {
        "C",
        "Mn",
        "Cr",
        "W",
        "V",
        "Ta",
    }

    three_decimal_elements = {
        "Si",
        "P",
        "S",
        "Ni",
        "Mo",
        "N",
        "Co",
        "Nb",
        "Cu",
        "Al",
    }

    if element in two_decimal_elements:
        return round(float(value), 2)

    if element in three_decimal_elements:
        return round(float(value), 3)

    return round(float(value), 4)



# Candidate encoding and feature projection

def create_individual():
    individual = {}

    for element in COMPOSITION_COLUMNS:
        lower, upper = ELEMENT_BOUNDS[element]

        if lower == upper:
            value = lower
        else:
            value = random.uniform(lower, upper)

        individual[element] = round_element_value(value, element)

    return individual


def build_creep_input(population, stress):
    rows = []

    for individual in population:
        row = {}

        for column in X_train_creep.columns:
            if column == "temperature":
                row[column] = CREEP_TEMPERATURE
            elif column == "stress":
                row[column] = stress
            else:
                row[column] = individual[column]

        rows.append(row)

    return pd.DataFrame(rows, columns=X_train_creep.columns)


def build_yield_input(population):
    rows = [
        {
            column: individual[column]
            for column in X_train_yield.columns
        }
        for individual in population
    ]

    return pd.DataFrame(rows, columns=X_train_yield.columns)



# Creep-line operators

def calculate_creep_lines(life_70, life_140):
    life_70 = np.asarray(life_70, dtype=float)
    life_140 = np.asarray(life_140, dtype=float)

    slopes = np.full(len(life_70), np.nan)
    intercepts = np.full(len(life_70), np.nan)

    valid = (
        np.isfinite(life_70)
        & np.isfinite(life_140)
        & (life_70 > life_140)
        & (life_140 > 0)
    )

    log_life_70 = np.full(len(life_70), np.nan)
    log_life_140 = np.full(len(life_70), np.nan)

    log_life_70[valid] = np.log10(life_70[valid])
    log_life_140[valid] = np.log10(life_140[valid])

    denominator = log_life_140 - log_life_70
    valid = valid & np.isfinite(denominator) & (np.abs(denominator) > 1e-12)

    slopes[valid] = (
        np.log10(STRESS_HIGH) - np.log10(STRESS_LOW)
    ) / denominator[valid]

    intercepts[valid] = (
        np.log10(STRESS_LOW)
        - slopes[valid] * log_life_70[valid]
    )

    return slopes, intercepts


def curve_distance(candidate_result, old_result):
    candidate_stress = 10 ** (
        candidate_result["slope"]
        * np.log10(CURVE_COMPARISON_TIMES)
        + candidate_result["intercept"]
    )

    old_stress = 10 ** (
        old_result["slope"]
        * np.log10(CURVE_COMPARISON_TIMES)
        + old_result["intercept"]
    )

    relative_difference = (
        np.abs(candidate_stress - old_stress)
        / np.maximum(old_stress, 1e-12)
    )

    return float(np.mean(relative_difference))



# Diversity metrics

def composition_distance(individual_1, individual_2):
    differences = []

    for element in VALID_DIVERSITY_COLUMNS:
        lower, upper = ELEMENT_BOUNDS[element]
        element_range = upper - lower

        if element_range <= 0:
            continue

        normalized_difference = (
            individual_1[element] - individual_2[element]
        ) / element_range

        differences.append(normalized_difference ** 2)

    if not differences:
        return 0.0

    return float(np.sqrt(np.mean(differences)))


def count_different_elements(individual_1, individual_2):
    count = 0

    for element, threshold in ELEMENT_DIFFERENCE_THRESHOLDS.items():
        if element not in individual_1 or element not in individual_2:
            continue

        if abs(individual_1[element] - individual_2[element]) >= threshold:
            count += 1

    return count


def composition_is_distinct(
    individual,
    selected_alloys,
    minimum_distance,
):
    if not selected_alloys:
        return True, np.inf

    distances = []

    for old_alloy in selected_alloys:
        distance = composition_distance(individual, old_alloy)
        distances.append(distance)

        if (
            distance < minimum_distance
            or count_different_elements(individual, old_alloy)
            < MINIMUM_DIFFERENT_ELEMENTS
        ):
            return False, min(distances)

    return True, min(distances)


def performance_is_distinct(candidate_result, selected_results):
    if not selected_results:
        return True, np.inf

    distances = []

    for old_result in selected_results:
        distance = curve_distance(candidate_result, old_result)
        distances.append(distance)

        if distance < MINIMUM_CURVE_DISTANCE:
            return False, min(distances)

    return True, min(distances)



# Constrained objective functional

def create_run_weights(base_weights):
    weights = np.asarray(base_weights, dtype=float)

    weights += np.random.uniform(
        -0.04,
        0.04,
        size=len(weights),
    )

    weights = np.clip(weights, 0.05, None)
    weights /= weights.sum()

    return tuple(float(value) for value in weights)


def evaluate_population(
    population,
    selected_alloys,
    selected_results,
    minimum_distance,
    objective_weights,
):
    life_70_values = model_creep.predict(
        build_creep_input(population, STRESS_LOW)
    )

    life_140_values = model_creep.predict(
        build_creep_input(population, STRESS_HIGH)
    )

    yield_values = model_yield.predict(
        build_yield_input(population)
    )

    slopes, intercepts = calculate_creep_lines(
        life_70_values,
        life_140_values,
    )

    slope_weight, intercept_weight, yield_weight, life_weight = (
        objective_weights
    )

    evaluations = []

    for index, individual in enumerate(population):
        life_70 = float(life_70_values[index])
        life_140 = float(life_140_values[index])
        yield_strength = float(yield_values[index])

        slope = (
            float(slopes[index])
            if np.isfinite(slopes[index])
            else None
        )

        intercept = (
            float(intercepts[index])
            if np.isfinite(intercepts[index])
            else None
        )

        result = {
            "fitness": 1e-12,
            "valid": False,
            "life_70": life_70,
            "life_140": life_140,
            "yield_strength": yield_strength,
            "slope": slope,
            "intercept": intercept,
            "nearest_curve_distance": np.nan,
        }

        if (
            not np.isfinite(life_70)
            or not np.isfinite(life_140)
            or not np.isfinite(yield_strength)
            or life_70 <= life_140
            or life_140 <= 0
            or slope is None
            or intercept is None
        ):
            evaluations.append(result)
            continue

        if not (
            REFERENCE_SLOPE <= slope < 0
            and intercept >= REFERENCE_INTERCEPT
            and YIELD_MINIMUM <= yield_strength <= YIELD_MAXIMUM
        ):
            evaluations.append(result)
            continue

        composition_valid, _ = composition_is_distinct(
            individual,
            selected_alloys,
            minimum_distance,
        )

        if not composition_valid:
            evaluations.append(result)
            continue

        candidate_result = {
            "slope": slope,
            "intercept": intercept,
            "life_70": life_70,
            "life_140": life_140,
            "yield_strength": yield_strength,
        }

        performance_valid, nearest_curve_distance = (
            performance_is_distinct(
                candidate_result,
                selected_results,
            )
        )

        result["nearest_curve_distance"] = nearest_curve_distance

        if not performance_valid:
            evaluations.append(result)
            continue

        slope_score = float(np.clip(
            (slope - REFERENCE_SLOPE)
            / abs(REFERENCE_SLOPE),
            0.0,
            1.0,
        ))

        intercept_score = float(np.clip(
            (intercept - REFERENCE_INTERCEPT)
            / REFERENCE_INTERCEPT,
            0.0,
            1.0,
        ))

        life_score = float(np.clip(
            np.log10(life_70) - np.log10(10000),
            0.0,
            1.0,
        ))

        yield_score = 1.0

        if selected_results:
            diversity_score = float(np.clip(
                nearest_curve_distance / 0.08,
                0.0,
                1.0,
            ))
        else:
            diversity_score = 1.0

        fitness = (
            1.0
            + 0.85 * (
                slope_weight * slope_score
                + intercept_weight * intercept_score
                + yield_weight * yield_score
                + life_weight * life_score
            )
            + 0.15 * diversity_score
        )

        result["fitness"] = float(fitness)
        result["valid"] = True

        evaluations.append(result)

    return evaluations



# Genetic operators

def crossover_and_mutate(parent_1, parent_2):
    child = {}

    for element in COMPOSITION_COLUMNS:
        lower, upper = ELEMENT_BOUNDS[element]

        if lower == upper:
            child[element] = lower
            continue

        value = (
            parent_1[element]
            if random.random() < 0.5
            else parent_2[element]
        )

        if random.random() < MUTATION_RATE:
            value = random.uniform(lower, upper)

        child[element] = round_element_value(value, element)

    return child


def individual_key(individual):
    return tuple(
        individual[element]
        for element in COMPOSITION_COLUMNS
    )


def remove_duplicates_and_refill(population):
    unique_population = []
    seen = set()

    for individual in population:
        key = individual_key(individual)

        if key not in seen:
            seen.add(key)
            unique_population.append(individual)

    while len(unique_population) < POPULATION_SIZE:
        individual = create_individual()
        key = individual_key(individual)

        if key not in seen:
            seen.add(key)
            unique_population.append(individual)

    return unique_population[:POPULATION_SIZE]



# Single-candidate evolutionary kernel

def run_single_alloy_ga(
    selected_alloys,
    selected_results,
    minimum_distance,
    objective_weights,
    restart_seed,
):
    random.seed(restart_seed)
    np.random.seed(restart_seed)

    population = [
        create_individual()
        for _ in range(POPULATION_SIZE)
    ]

    best_individual = None
    best_result = None
    history = []

    last_best = -np.inf
    no_improvement_count = 0

    for _ in range(GENERATIONS):
        evaluations = evaluate_population(
            population,
            selected_alloys,
            selected_results,
            minimum_distance,
            objective_weights,
        )

        ranked = sorted(
            zip(population, evaluations),
            key=lambda item: item[1]["fitness"],
            reverse=True,
        )

        valid_ranked = [
            item
            for item in ranked
            if item[1]["valid"]
        ]

        if valid_ranked:
            generation_best_individual = valid_ranked[0][0]
            generation_best_result = valid_ranked[0][1]
            generation_best_fitness = generation_best_result["fitness"]

            if (
                best_result is None
                or generation_best_fitness > best_result["fitness"]
            ):
                best_individual = generation_best_individual.copy()
                best_result = generation_best_result.copy()
        else:
            generation_best_fitness = 0.0

        history.append(generation_best_fitness)

        if (
            generation_best_fitness
            > last_best + MINIMUM_FITNESS_IMPROVEMENT
        ):
            last_best = generation_best_fitness
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if (
            no_improvement_count >= EARLY_STOPPING_PATIENCE
            and len(history) >= 31
        ):
            break

        elite_source = valid_ranked if valid_ranked else ranked

        next_generation = [
            individual.copy()
            for individual, _ in elite_source[:ELITE_SIZE]
        ]

        selection_weights = np.array(
            [
                evaluation["fitness"]
                if evaluation["valid"]
                else 1e-8
                for evaluation in evaluations
            ],
            dtype=float,
        )

        if (
            not np.all(np.isfinite(selection_weights))
            or selection_weights.sum() <= 0
        ):
            selection_weights = np.ones(len(population))

        parents = random.choices(
            population,
            weights=selection_weights,
            k=POPULATION_SIZE,
        )

        while len(next_generation) < POPULATION_SIZE:
            parent_1, parent_2 = random.sample(parents, 2)

            next_generation.append(
                crossover_and_mutate(parent_1, parent_2)
            )

            if len(next_generation) < POPULATION_SIZE:
                next_generation.append(
                    crossover_and_mutate(parent_2, parent_1)
                )

        population = remove_duplicates_and_refill(
            next_generation
        )

    return best_individual, best_result, history



# Sequential constrained synthesis

selected_alloys = []
selected_results = []
all_histories = []

for alloy_index in range(NUMBER_OF_ALLOYS):
    objective_weights = create_run_weights(
        BASE_OBJECTIVE_WEIGHTS[alloy_index]
    )

    current_distance = INITIAL_MINIMUM_DISTANCE
    alloy_found = False

    while current_distance >= MINIMUM_ALLOWED_DISTANCE:
        for restart_index in range(MAX_RESTARTS_PER_DISTANCE):
            restart_seed = (
                RUN_RANDOM_SEED
                + alloy_index * 1000
                + restart_index * 100
                + int(current_distance * 1000)
            )

            best_individual, best_result, history = (
                run_single_alloy_ga(
                    selected_alloys,
                    selected_results,
                    current_distance,
                    objective_weights,
                    restart_seed,
                )
            )

            if (
                best_individual is not None
                and best_result is not None
                and best_result["valid"]
            ):
                selected_alloys.append(best_individual.copy())

                selected_results.append({
                    "slope": best_result["slope"],
                    "intercept": best_result["intercept"],
                    "life_70": best_result["life_70"],
                    "life_140": best_result["life_140"],
                    "yield_strength": best_result["yield_strength"],
                })

                all_histories.append(history)
                alloy_found = True
                break

        if alloy_found:
            break

        current_distance = round(
            current_distance - DISTANCE_REDUCTION_STEP,
            4,
        )

    if not alloy_found:
        break



# Composition-only projection

output_rows = []

for alloy_number, individual in enumerate(
    selected_alloys,
    start=1,
):
    row = {
        "Alloy Number": alloy_number,
    }

    for element in VALID_DISPLAY_COLUMNS:
        row[element] = individual[element]

    output_rows.append(row)


output_df = pd.DataFrame(output_rows)

output_columns = (
    ["Alloy Number"]
    + VALID_DISPLAY_COLUMNS
)

if not output_df.empty:
    output_df = output_df[output_columns]

output_df.to_excel(
    OUTPUT_EXCEL,
    index=False,
    engine="openpyxl",
)



# Workbook rendering policy

workbook = load_workbook(OUTPUT_EXCEL)
worksheet = workbook.active

header_to_column = {
    cell.value: cell.column
    for cell in worksheet[1]
}

two_decimal_columns = {
    "C",
    "Mn",
    "Cr",
    "W",
    "V",
    "Ta",
}

three_decimal_columns = {
    "Si",
    "Ni",
    "Mo",
    "Co",
    "Cu",
    "Al",
}

for column_name in two_decimal_columns:
    if column_name in header_to_column:
        column_number = header_to_column[column_name]

        for row_number in range(
            2,
            worksheet.max_row + 1,
        ):
            worksheet.cell(
                row=row_number,
                column=column_number,
            ).number_format = "0.##"

for column_name in three_decimal_columns:
    if column_name in header_to_column:
        column_number = header_to_column[column_name]

        for row_number in range(
            2,
            worksheet.max_row + 1,
        ):
            worksheet.cell(
                row=row_number,
                column=column_number,
            ).number_format = "0.###"

workbook.save(OUTPUT_EXCEL)



# Aggregate convergence functional

if all_histories:
    maximum_length = max(
        len(history)
        for history in all_histories
    )

    padded_fitness_histories = []

    for history in all_histories:
        history_array = np.asarray(
            history,
            dtype=float,
        )

        if len(history_array) < maximum_length:
            fill_value = (
                history_array[-1]
                if len(history_array) > 0
                else 0.0
            )

            history_array = np.pad(
                history_array,
                (
                    0,
                    maximum_length - len(history_array),
                ),
                mode="constant",
                constant_values=fill_value,
            )

        padded_fitness_histories.append(
            history_array
        )

    mean_best_fitness = np.mean(
        np.vstack(padded_fitness_histories),
        axis=0,
    )

    total_loss = 1.0 / (
        1.0 + np.maximum(mean_best_fitness, 0.0)
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        np.arange(1, len(total_loss) + 1),
        total_loss,
        linewidth=2,
    )

    plt.xlabel("Generation")
    plt.ylabel("Total loss")
    plt.title("Overall Optimisation Loss")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_LOSS_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()